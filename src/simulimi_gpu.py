"""
Simulimi i shumë roverave njëkohësisht (batch), në GPU ose CPU.

Rregullat janë po ato të morphing_udp.py të ESA-s (lëvizja, shpejtësia,
ndërrimi i formës, rrjeti neural, nota). Ndryshimi i vetëm:
ESA lëviz 1 rover në 1 skenar në një kohë (30 skenarë njëri pas tjetrit),
kurse këtu lëvizin B rovera x 30 skenarë = B*30 rovera përnjëherë.

Kufizim: të gjithë roverat në një batch duhet të kenë të njëjtat 7 gjene
të fundit (numrat e plotë). Në projektin tonë këto mbahen fikse, pra në rregull.
"""
import numpy as np
import torch
import torch.nn.functional as F
import morphing_udp as M

# ESA e mban këndin si numër numpy; me numpy 2 ai bëhet float32, me numpy 1 float64.
# E kopjojmë të njëjtën saktësi që rezultatet të jenë sa më afër ESA-s.
_KENDI = torch.float32 if isinstance(0 + M.MAX_DA * np.float32(0.5), np.float32) else torch.float64


class SimulimiGPU:
    def __init__(self, udp, pajisja=None):
        if pajisja is None:
            pajisja = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = torch.device(pajisja)
        torch.backends.cudnn.allow_tf32 = False      # saktësi e plotë float32
        torch.backends.cuda.matmul.allow_tf32 = False
        d = self.dev

        # 6 hartat në një tensor të vetëm (të mbushura me 0 deri te madhësia më e madhe)
        H = [s[0] for s in udp.env.heightmap_sizes]
        W = [s[1] for s in udp.env.heightmap_sizes]
        Hm, Wm = max(H), max(W)
        hartat = torch.zeros(M.MAPS_PER_EVALUATION, Hm, Wm)
        for i, h in enumerate(udp.env.heightmaps):
            hartat[i, :h.shape[0], :h.shape[1]] = h
        self.hartat = hartat.flatten().to(d)
        self.Wm = Wm

        # 30 skenarët: harta, starti, mostra, kufijtë
        harta = torch.arange(M.MAPS_PER_EVALUATION).repeat_interleave(M.SCENARIOS_PER_MAP)
        P = M.SCENARIO_POSITIONS.reshape(-1, 4).float()
        self.start = P[:, 0:2].to(d)
        self.mostra = P[:, 2:4].to(d)
        self.fillimi_hartes = (harta * Hm * Wm).to(d)
        self.Hs = torch.tensor(H)[harta].to(d)
        self.xmin = self.ymin = M.MIN_BORDER_DISTANCE
        self.xmax = (torch.tensor(W)[harta] - M.MIN_BORDER_DISTANCE).float().to(d)
        self.ymax = (torch.tensor(H)[harta] - M.MIN_BORDER_DISTANCE).float().to(d)

        # zhvendosjet për prerjen 89x89 rreth roverit
        r = torch.arange(-M.VIEW_LEFT, M.VIEW_RIGHT)
        self.zhvendosjet = (r[:, None] * Wm + r[None, :]).flatten().to(d)

        # rrjeta për rrotullimin (njëlloj si torchvision rotate), vetëm 11x11 në qendër
        n = M.VISIBLE_SIZE + 1
        x = torch.linspace(-n * 0.5 + 0.5, n * 0.5 + 0.5 - 1, steps=n)
        baza = torch.empty(n, n, 3)
        baza[..., 0] = x[None, :]
        baza[..., 1] = x[:, None]
        baza[..., 2] = 1
        a, b = M.VIEW_LEFT - M.MODE_VIEW_LEFT, M.VIEW_LEFT + M.MODE_VIEW_RIGHT
        self.baza = baza[a:b, a:b].reshape(1, -1, 3).to(d)
        self.gjysma = torch.tensor([0.5 * n, 0.5 * n], device=d)

    # ------------------------------------------------------------------
    def _pesha(self, rovera):
        """Nxjerr peshat e çdo roveri me kodin e ESA-s dhe i bashkon në tensora."""
        gjenet = np.asarray(rovera[0])[-7:]
        for x in rovera:
            assert np.array_equal(np.asarray(x)[-7:], gjenet), "7 gjenet e fundit duhet të jenë të njëjta"
        R = [M.Rover(np.asarray(x)) for x in rovera]
        c0 = R[0].Control
        self.aktivizimet = [c0.activation1, c0.activation2, c0.activation3, c0.activation4, c0.activation5]
        self.pool1, self.pool2 = c0.pool1, c0.pool2
        bashko = lambda f: torch.stack([f(r) for r in R]).to(self.dev)
        p = {}
        p["format"] = bashko(lambda r: r.form_masks.reshape(M.NUMBER_OF_MODES, -1))
        for emri in ["inp", "conv", "conv2", "lin2", "lin3", "lin4", "recurr", "output"]:
            p[emri + ".w"] = bashko(lambda r: getattr(r.Control, emri).weight)
            if getattr(c0, emri).bias is not None:
                p[emri + ".b"] = bashko(lambda r: getattr(r.Control, emri).bias)
        return p

    @staticmethod
    def _linear(x, w, b=None):
        # x [B,30,hyrje], w [B,dalje,hyrje]  ->  [B,30,dalje]
        y = torch.bmm(x, w.transpose(1, 2))
        return y if b is None else y + b[:, None, :]

    @staticmethod
    def _shpejtesia(forma, pamja):
        # e njëjta formulë si velocity_function e ESA-s, për shumë rovera njëherësh
        fn = forma.norm(dim=-1)
        mn = pamja.norm(dim=-1)
        lum = (2 * fn * mn + M.EPS_C) / (fn ** 2 + mn ** 2 + M.EPS_C)
        dist = (2 - (forma / fn[..., None] - pamja / mn[..., None]).norm(dim=-1)) * 0.5
        metrika = (1 - dist * lum.sqrt()) * 2
        return 1.0 / (1 + metrika ** 3)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def nota(self, rovera, detajet=False):
        """Kthen notën (fitness) e secilit rover, si udp.fitness(x)[0].
        Me detajet=True kthen edhe notën e secilit nga 30 skenarët."""
        d = self.dev
        p = self._pesha(rovera)
        B, S = len(rovera), self.start.shape[0]
        a1, a2, a3, a4, a5 = self.aktivizimet

        poz = self.start[None].repeat(B, 1, 1)                 # [B,30,2]
        kendi = torch.zeros(B, S, dtype=_KENDI, device=d)
        modi = torch.zeros(B, S, dtype=torch.long, device=d)
        pritja = torch.zeros(B, S, dtype=torch.long, device=d)  # cooldown
        efikasiteti = torch.zeros(B, S, device=d)
        latent = torch.zeros(B, S, M.NETWORK_SETUP["hidden_neurons"][1], device=d)

        dv = self.mostra[None] - poz
        dist0 = dv.norm(dim=-1)                                  # largësia fillestare
        koha_min = dist0 / M.MAX_VELOCITY
        perfundoi = torch.zeros(B, S, dtype=torch.bool, device=d)
        rezultati = torch.zeros(B, S, device=d)
        njesia = torch.eye(M.NUMBER_OF_MODES, device=d)

        for t in range(M.SIM_TIME_STEPS):
            # 1) pamja e terrenit 89x89 rreth secilit rover
            col = torch.round(poz[..., 0]).long()
            row = self.Hs[None] - torch.round(poz[..., 1]).long()
            idx = self.fillimi_hartes[None] + row * self.Wm + col
            prerja = self.hartat[idx[..., None] + self.zhvendosjet].reshape(B, S, M.VISIBLE_SIZE + 1, M.VISIBLE_SIZE + 1)
            v = M.VIEW_LEFT
            pamja_rrjetit = (prerja - prerja[..., v:v + 1, v:v + 1]) / 255.

            # 2) terreni ku qëndron roveri, i rrotulluar sipas drejtimit (si torchvision rotate)
            kendi_gradë = 90 - kendi / np.pi * 180
            rad = torch.deg2rad(-kendi_gradë.double())
            c, s = torch.cos(rad), torch.sin(rad)
            zero = torch.zeros_like(c)
            theta = torch.stack([c, s, zero, -s, c, zero], dim=-1).float().reshape(-1, 2, 3)
            rrjeta = torch.bmm(self.baza.expand(B * S, -1, -1), theta.transpose(1, 2) / self.gjysma)
            rrjeta = rrjeta.reshape(B * S, 2 * M.MODE_VIEW_LEFT + 1, 2 * M.MODE_VIEW_LEFT + 1, 2)
            pamja_modit = F.grid_sample(prerja.reshape(B * S, 1, prerja.shape[-2], prerja.shape[-1]), rrjeta,
                                        mode="bilinear", padding_mode="zeros", align_corners=False)
            pamja_modit = pamja_modit.reshape(B, S, -1)
            q = pamja_modit.shape[-1] // 2
            pamja_modit = pamja_modit - pamja_modit[..., q:q + 1] + 1

            # 3) gjendja e roverit (hyrja e rrjetit)
            kendi_mostres = torch.atan2(dv[..., 1].double(), dv[..., 0].double()).to(_KENDI)
            diff = ((kendi_mostres - kendi + np.pi) % (2 * np.pi)) - np.pi
            gjendja = torch.cat([
                efikasiteti[..., None],
                (pritja.float() / M.MODE_COOLDOWN)[..., None],
                (diff / np.pi).float()[..., None],
                (dv.norm(dim=-1) / dist0)[..., None],
                (kendi / np.pi / 2).float()[..., None],
                njesia[modi]], dim=-1)

            # 4) rrjeti neural, për të gjithë roverat njëherësh (conv me grupe = 1 grup për rover)
            x = pamja_rrjetit.permute(1, 0, 2, 3)                 # [30,B,89,89]
            x = F.conv2d(x, p["conv.w"].reshape(-1, *p["conv.w"].shape[2:]), p["conv.b"].reshape(-1),
                         stride=M.NETWORK_SETUP["stride"], dilation=M.NETWORK_SETUP["dilation"], groups=B)
            y = self._linear(gjendja, p["inp.w"], p["inp.b"])
            x, y = a1(x), a2(y)
            x = self.pool1(x)
            x = F.conv2d(x, p["conv2.w"].reshape(-1, *p["conv2.w"].shape[2:]), p["conv2.b"].reshape(-1),
                         stride=M.NETWORK_SETUP["stride"], dilation=M.NETWORK_SETUP["dilation"], groups=B)
            x = self.pool2(a3(x))
            x = x.reshape(S, B, -1).permute(1, 0, 2)              # [B,30,256]
            x = self._linear(x, p["lin2.w"]) + self._linear(y, p["lin3.w"], p["lin3.b"])
            x = a4(x)
            x = self._linear(x, p["lin4.w"], p["lin4.b"]) + self._linear(latent, p["recurr.w"])
            latent = a5(x)
            dalja = self._linear(latent, p["output.w"], p["output.b"])
            komanda_modit = dalja[..., 0]
            komanda_kendit = torch.clamp(dalja[..., -1], min=-1, max=1)

            # 5) shpejtësia me formën aktuale, dhe ndërrimi i formës
            format = p["format"]                                   # [B,4,121]
            forma_tani = torch.gather(format, 1, modi[..., None].expand(-1, -1, format.shape[-1]))
            shp = self._shpejtesia(forma_tani, pamja_modit)
            efikasiteti = shp
            kushti = (pritja == 0) & (komanda_modit > 0)
            te_gjitha = self._shpejtesia(format[:, None], pamja_modit[:, :, None])   # [B,30,4]
            modi_ri = te_gjitha.argmax(dim=-1)
            pritja = torch.where(kushti & (modi_ri != modi), M.MODE_COOLDOWN + 1, pritja)
            modi = torch.where(kushti, modi_ri, modi)
            pritja = torch.where(pritja > 0, pritja - 1, pritja)

            # 6) lëvizja
            drejtimi = torch.stack([torch.cos(kendi), torch.sin(kendi)], dim=-1).float()
            poz_re = poz + M.MAX_DV * shp[..., None] * drejtimi
            kendi = kendi + M.MAX_DA * komanda_kendit.to(_KENDI)

            # 7) a doli nga harta / a e arriti mostrën?
            dv_re = self.mostra[None] - poz_re
            dist = dv_re.norm(dim=-1)
            jashte = ~((self.xmin <= poz_re[..., 0]) & (poz_re[..., 0] <= self.xmax[None]) &
                       (self.ymin <= poz_re[..., 1]) & (poz_re[..., 1] <= self.ymax[None]))
            arriti = (~jashte) & (dist <= M.SAMPLE_RADIUS)
            nota_jashte = (1 + dist / dist0) * (M.MAX_TIME / koha_min)
            nota_arriti = (t * M.DELTA_TIME) / koha_min
            rezultati = torch.where(~perfundoi & jashte, nota_jashte, rezultati)
            rezultati = torch.where(~perfundoi & arriti, nota_arriti, rezultati)
            perfundoi = perfundoi | jashte | arriti

            # roverat që përfunduan nuk lëvizin më
            poz = torch.where(perfundoi[..., None], poz, poz_re)
            dv = self.mostra[None] - poz
            if bool(perfundoi.all()):
                break

        # ata që nuk arritën brenda 500 hapave
        nota_fund = (1 + dv.norm(dim=-1) / dist0) * (M.MAX_TIME / koha_min)
        rezultati = torch.where(perfundoi, rezultati, nota_fund)
        notat = rezultati.mean(dim=1).double().cpu().numpy()
        return (notat, rezultati.cpu().numpy()) if detajet else notat


class VleresuesiGPU:
    """Si Vleresuesi i algoritmet.py, por vlerëson të gjithë roverat njëherësh në GPU.
    Mund t'u jepet të njëjtave algoritme: hill_climbing(v, ...), cmaes(v, ...)."""
    def __init__(self, udp, pajisja=None):
        self.sim = SimulimiGPU(udp, pajisja)
        self.lb, self.ub = map(np.array, udp.get_bounds())
        self.vleresime = 0

    def __call__(self, rovera):
        self.vleresime += len(rovera)
        return list(self.sim.nota(rovera))
