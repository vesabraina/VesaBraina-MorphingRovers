# Morphing Rovers: Dizajni dhe Analiza e Algoritmeve

Projekt për lëndën "Dizajni dhe Analiza e Algoritmeve", mbi sfidën e ESA-s **SpOC-2 Morphing Rovers**.

Përshkrimi zyrtar i problemit: https://optimize.esa.int/challenge/spoc-2-morphing-rovers/About

## Përmbledhja

| | Nota (më e ulët = më mirë) |
|---|---|
| Roveri shembull i ESA-s (pika e nisjes) | 7.98 |
| **Zgjidhja jonë finale** (e konfirmuar me funksionin e ESA-s) | **2.2326** |
| Vendi i 10-të në leaderboard e ESA-s | 2.685 |
| Rekordi në leaderboard (Team HRI) | 1.856 |

Nga **7.98 në 2.2326**, me 4 algoritme optimizimi, simulim në GPU 143 herë më të shpejtë se kodi i ESA-s, dhe 22 orë optimizim në GPU.
Me **2.2326**, zgjidhja jonë do të ishte në **top 10** të leaderboard-it të ESA-s.

## Problemi
Një rover në Mars duhet të arrijë te një mostër në 30 skenarë (6 harta × 5 skenarë), brenda 500 hapave.
Roveri ka 4 forma (për terrene të ndryshme) dhe një rrjet neural që vendos drejtimin dhe formën.
I gjithë roveri përshkruhet me një varg prej **19 133 numrash**:
- 484 numra: 4 format e roverit (4 × 11 × 11)
- 18 642 numra: peshat e rrjetit neural
- 7 numra të plotë: arkitektura e rrjetit (këta mbeten fiksë, optimizojmë 19 126 numrat e tjerë)

Funksioni i vlerësimit (nga ESA) e simulon roverin në të 30 skenarët dhe kthen një notë. **Sa më e ulët nota, aq më mirë.**

## Qëllimi
Të gjejmë me algoritme optimizimi pa derivate roverin me notën më të ulët,
t'i krahasojmë algoritmet (nota, numri i vlerësimeve, koha),
dhe ta bëjmë kërkimin më të shpejtë (CPU paralel dhe GPU).

## Algoritmet dhe pse këto
Funksioni i vlerësimit është "kuti e zezë": simulim pa formulë dhe pa derivat.
Prandaj nuk mund të përdoren gradient descent, programimi dinamik apo brute force
(hapësira e kërkimit ka 19 133 numra realë). Përdorim algoritme optimizimi pa derivate
(metaheuristika), nga më i thjeshti te më i avancuari:

| Algoritmi | Ideja | Përparësia | Dobësia |
|---|---|---|---|
| Random Search | Provo rovera krejt të rastësishëm, mbaje më të mirin | Shumë i thjeshtë, pikë krahasimi | Nuk mëson asgjë nga provat |
| Hill Climbing | Ndrysho pak roverin më të mirë, pranoje nëse përmirësohet | Përmirësim i shpejtë | Ngec në optimum lokal |
| Algoritmi gjenetik | Popullatë roverash, kryqëzim dhe mutacion | Shmang ngecjen | Kërkon më shumë vlerësime |
| CMA-ES | Mëson drejtimin dhe madhësinë e hapit të kërkimit | Standard për probleme me shumë numra realë | Më kompleks, varet nga hapi fillestar |

Të katër algoritmet janë në `src/algoritmet.py` dhe përdorin të njëjtin vlerësues, që krahasimi të jetë i drejtë.

## Rruga e punës (7 faza)
1. **Stafeta:** algoritmet u ekzekutuan njëri pas tjetrit, secili nga roveri më i mirë i atij para tij:
   7.98 → Random Search 7.488 → Hill Climbing 5.421 → Algoritmi gjenetik 4.739 → CMA-ES **4.618**
2. **Krahasimi head to head:** të 4 algoritmet nisën nga i njëjti rover (4.618) me të njëjtin buxhet (~40 vlerësime).
   Fitoi Hill Climbing me **4.010**.
3. **Gara e gjatë:** vetëm fituesi, 50 raunde (~6 orë) me hap 0.02: 4.010 → **2.6455**. Pas raundit 22 ngeci (optimum lokal).
4. **Hill Climbing me hap të ndryshueshëm:** hapat 0.05 (për të dalë nga ngecja) dhe 0.01 (për rregullim të imët) me radhë.
   Rezultati: 2.6455 → **2.5657**, pastaj ngeci përsëri.
5. **CMA-ES nga zgjidhja më e mirë:** CMA-ES me hap 0.01 nisi nga 2.5657 dhe arriti në **2.5059**.
   CMA-ES mëson drejtimin ku ia vlen të lëvizë, prandaj doli nga ngecja ku ishte Hill Climbing.
   Një provë e dytë me hapa 0.02/0.005 (50 raunde) nuk e përmirësoi më.
6. **Simulimi në GPU:** e rishkruam simulimin që GPU të lëvizë shumë rovera njëkohësisht.
   Rezultati: **143 herë më shpejt** se kodi i ESA-s, me notë pothuajse identike.
7. **Optimizimi i gjatë në GPU (22 orë):** CMA-ES nga 2.5059, me vlerësim në GPU.
   Provoi **463 744 rovera** (në vend të ~2 000) dhe e uli notën: 2.5059 → **2.2326**.

**Shtesë:** një algoritëm i pestë i propozuar nga një LLM, i krahasuar me 4 algoritmet (notebook 16), dhe pamja e roverit final me mjetet zyrtare të ESA-s (notebook 17).

## Teknologjia dhe burimet
- Gjuha: Python (Jupyter notebooks në Kaggle, CPU dhe GPU T4)
- Libraritë: numpy, PyTorch, matplotlib, cma
- Përshkrimi i problemit: https://optimize.esa.int/challenge/spoc-2-morphing-rovers/About
- Funksioni i vlerësimit dhe të dhënat: repository zyrtar i ESA-s, https://github.com/esa/SpOC2
- Algoritmet e optimizimit, eksperimentet dhe simulimi në GPU: puna ime

## Struktura
```
VesaBraina-MorphingRovers/
├── notebooks/                      # Eksplorimi dhe eksperimentet
│   ├── 01_Setup.ipynb              # Setup në Kaggle, roveri shembull i ESA-s
│   ├── 02_Eksplorimi.ipynb         # Hartat, koordinatat, rrugët e roverit
│   ├── 03_RandomSearch.ipynb       # Algoritmi 1: Random Search
│   ├── 04_KohaCPUvsGPU.ipynb       # Matja e kohës CPU kundër GPU
│   ├── 05_HillClimbing.ipynb       # Algoritmi 2: Hill Climbing
│   ├── 06_AlgoritmiGjenetik.ipynb  # Algoritmi 3: Algoritmi gjenetik
│   ├── 07_CMAES.ipynb              # Algoritmi 4: CMA-ES (diagonal)
│   ├── 08_Test.ipynb               # Testi i dataset-eve dhe vlerësimit paralel
│   ├── 09_Krahasimi.ipynb          # Krahasimi head to head i 4 algoritmeve
│   ├── 10_ZgjidhjaFinale.ipynb     # Hill Climbing i gjatë: 2.6455
│   ├── 11_ZgjidhjaFinale2.ipynb    # Hill Climbing me hapa 0.05/0.01: 2.5657
│   ├── 12_CMAES_Finale.ipynb       # CMA-ES nga 2.5657: 2.5059
│   ├── 13_CMAES_Finale2.ipynb      # CMA-ES me hapa 0.02/0.005: pa përmirësim
│   ├── 14_GPU_Bonus.ipynb          # Simulimi në GPU: 143x më shpejt
│   ├── 15_Optimizimi_Gjate.ipynb   # CMA-ES në GPU, 22 orë: 2.2326
│   ├── 16_LLM_Bonus.ipynb          # Algoritmi i një LLM-je kundër 4 algoritmeve
│   └── 17_Roveri_Final.ipynb       # Roveri final: nota në 30 skenarë dhe rrugët
├── src/
│   ├── algoritmet.py               # 4 algoritmet + vlerësim paralel në CPU
│   ├── pergatitja.py               # Setup-i i ESA-s (clone + 2 rregullime)
│   └── simulimi_gpu.py             # Simulimi i shumë roverave njëkohësisht në GPU
├── checkpoints/                    # Roverat më të mirë (.npy)
│   ├── gjate_best.npy              # Roveri final: 2.2326
│   └── gjate_historia.npy          # Nota gjatë 22 orëve të optimizimit
├── images/                         # Grafikët e rezultateve
├── requirements.txt                # Libraritë: numpy, torch, torchvision, imageio, matplotlib, cma
└── README.md
```
Notebook-et 01-07 janë eksplorimi hap pas hapi; nga 08 e tutje përdoret kodi final nga `src/`.

## Rezultatet
| Metoda | Nota më e mirë | Vlerësime | Koha |
|---|---|---|---|
| Roveri shembull i ESA-s | 7.98 | 1 | 24 s |
| Random Search | 7.488 | 10 | 312 s |
| Hill Climbing | 5.421 | 15 | 385 s |
| Algoritmi gjenetik | 4.739 | 38 | 775 s |
| CMA-ES | 4.618 | 30 | 818 s |
| Hill Climbing (head to head, paralel) | **4.010** | 41 | 470 s |
| Hill Climbing i gjatë | **2.6455** | 2 000 | ~5.8 orë |
| Hill Climbing me hapa 0.05/0.01 | **2.5657** | 2 000 | ~6 orë |
| CMA-ES nga 2.5657 (sigma 0.01) | **2.5059** | 2 000 | ~5.7 orë |
| CMA-ES me hapa 0.02/0.005 | 2.5059 (pa përmirësim) | 2 000 | ~5.7 orë |
| **CMA-ES në GPU, optimizimi i gjatë** | **2.2326** | 463 744 | 22 orë (2 × 11) |

**Rekordi në leaderboard e ESA-s:** 1.856 (Team HRI)

**Vërejtje për algoritmin gjenetik:** nota 4.739 u gjet në popullatën e parë (me mutacion të roverit të Hill Climbing). Gjatë 5 gjeneratave mesatarja e popullatës u përmirësua (nga 7.397 në 6.738), por roveri më i mirë jo. Checkpoint-i i ruajtur (ga_best.npy), kur u vlerësua sërish, dha notën 4.828, prandaj CMA-ES nisi nga 4.828.


## Grafikët
### 1. Random Search
Nota e secilit prej 10 roverave të rastësishëm. Notat janë të shpërndara dhe nuk përmirësohen me kohë, sepse algoritmi nuk mëson nga provat. Më i miri: 7.488.

<img width="471" height="327" alt="random_search" src="https://github.com/user-attachments/assets/2201cf5a-3e6e-4d1f-8d25-c1c64ffac11f" />

### 2. Hill Climbing
Nota më e mirë pas çdo hapi. Vija vetëm bie ose mbetet njësoj, sepse pranohen vetëm ndryshimet që e përmirësojnë roverin. Nga 7.98 në 5.421 me 15 vlerësime, pastaj ngeci (optimum lokal).

<img width="471" height="327" alt="hill_climbing" src="https://github.com/user-attachments/assets/a42820f2-9b6f-4a95-9126-2e3435c6d77c" />

### 3. Algoritmi gjenetik
Nota më e mirë dhe mesatarja e popullatës për çdo gjeneratë. Më e mira (4.739) u gjet që në popullatën e parë dhe u ruajt falë elitizmit, ndërsa mesatarja ra nga 7.397 në 6.738, që tregon se e gjithë popullata po përmirësohej.

<img width="471" height="327" alt="algoritmi_gjenetik png" src="https://github.com/user-attachments/assets/d2255078-6ac9-466c-b1a0-12bf868af777" />

### 4. CMA-ES
Provimi i parë me hap 0.3 nuk e përmirësoi roverin (4.828): fëmijët kishin mesatarisht notë 9.5, sepse ndryshimi i 19 mijë numrave njëkohësisht me hap të madh e prish roverin. Me hap 0.02, nota ra nga 4.828 në **4.618** për 5 gjenerata. Mësimi: me kaq shumë numra, hapat duhet të jenë të vegjël.

<img width="551" height="407" alt="cmaes png" src="https://github.com/user-attachments/assets/fca7e0dd-af1e-41e1-8798-3d6ae3f1f72a" />

## Krahasimi head to head
Të 4 algoritmet nisën nga i njëjti rover (nota 4.618) me të njëjtin buxhet: ~40 vlerësime, vlerësim paralel në 4 procesorë.

| Algoritmi | Nota fillestare | Nota finale | Vlerësime | Koha (s) |
|---|---|---|---|---|
| Random Search | 4.618 | 4.618 | 41 | 553 |
| Hill Climbing | 4.618 | **4.010** | 41 | 470 |
| Algoritmi gjenetik | 4.618 | 4.206 | 43 | 500 |
| CMA-ES | 4.618 | 4.535 | 41 | 453 |

<img width="471" height="327" alt="krahasimi" src="https://github.com/user-attachments/assets/f266ab38-be3a-4c48-90a3-9559d5e5f495" />


**Fituesi: Hill Climbing.** Me pak vlerësime, ndryshimet e vogla mbi roverin më të mirë japin përmirësimin më të shpejtë. Random Search nuk përmirëson asgjë, sepse rovera krejt të rastësishëm janë shumë më të këqij se një rover i mirë. Gjenetiku dhe CMA-ES kanë nevojë për më shumë gjenerata që të mësojnë.


## Zgjidhja finale
1. **Hill Climbing i gjatë** (fituesi i krahasimit): 50 raunde × 40 vlerësime, hap 0.02, ~5.8 orë: **4.010 → 2.6455**. Pas raundit 22 ngeci (optimum lokal). Notebook: `10_ZgjidhjaFinale.ipynb`
2. **Hill Climbing me hapa 0.05/0.01**: hapi i madh për të dalë nga ngecja, i vogli për rregullim të imët: **2.6455 → 2.5657**. Notebook: `11_ZgjidhjaFinale2.ipynb`
3. **CMA-ES me hap 0.01**: **2.5657 → 2.5059**. Notebook: `12_CMAES_Finale.ipynb`
4. **CMA-ES me hapa 0.02/0.005**: 50 raunde të tjera, pa përmirësim. Notebook: `13_CMAES_Finale2.ipynb`
5. **CMA-ES në GPU për 22 orë**: **2.5059 → 2.2326**. Notebook: `15_Optimizimi_Gjate.ipynb` (më poshtë)

Çdo raund ruan roverin më të mirë në `checkpoints/`, kështu nuk humbet asgjë nëse Kaggle ndalet. Roveri final është `checkpoints/gjate_best.npy`.

## Shpejtësia: CPU dhe GPU
Një vlerësim me kodin e ESA-s zgjat ~24 s, sepse ESA lëviz **një rover në një kohë** në CPU, ndërsa algoritmeve u duhen mijëra vlerësime. E shpejtuam në dy hapa:

**1. Vlerësimi paralel në CPU (4 procesorë):** 4 rovera në 39 s në vend të ~96 s, rreth 2.5 herë më shpejt, me notë identike.

**2. Simulimi në GPU (`src/simulimi_gpu.py`, notebook 14):** e rishkruam simulimin që GPU të lëvizë **shumë rovera × 30 skenarë përnjëherë**, me të njëjtat rregulla si ESA.

| Si vlerësohet | Sekonda për 1 rover | Sa herë më shpejt se ESA |
|---|---|---|
| ESA, CPU, 1 rover | 24.5 | 1x |
| Simulimi ynë, CPU, 8 rovera | 5.65 | ~4x |
| Simulimi ynë, GPU, 1 rover | 1.65 | ~15x |
| Simulimi ynë, GPU, 8 rovera | 0.22 | ~110x |
| Simulimi ynë, GPU, 32-64 rovera | **0.171** | **143x** |

**Saktësia:** roveri 2.5059 merr 2.5084 në GPU (diferenca 0.1%), dhe roveri final merr 2.2325 në GPU dhe 2.2326 te ESA. Diferenca vjen nga rrumbullakime të vogla të numrave në GPU. Prandaj në optimizimin e gjatë, roveri më i mirë kontrollohet gjithmonë edhe me notën zyrtare të ESA-s.

Matja e parë (notebook 04, vetëm shtresa Conv2d, 1000 rovera): CPU 4.41 s, GPU 0.118 s, rreth 37 herë më shpejt.

## Optimizimi i gjatë në GPU (22 orë)
Qëllimi ishte një ekzekutim shumë i gjatë (1-2 ditë), për t'iu afruar sa më shumë rekordit. Vazhduam **vetëm me CMA-ES**, sepse krahasimin e algoritmeve e kishim bërë dhe CMA-ES dha notën më të mirë (2.5059).

Notebook `15_Optimizimi_Gjate.ipynb`:
- **Vlerësim në GPU:** 64 rovera njëkohësisht, rreth 10 s për gjeneratë, rreth 20 000 rovera në orë.
- **Rinisje me hapa të ndryshëm:** kur CMA-ES ngec (100 gjenerata pa përmirësim), rinis nga roveri më i mirë, herë duke ndryshuar krejt roverin, herë vetëm 4 format, herë vetëm rrjetin neural.
- **Kontroll me ESA çdo 30 minuta:** si "më i miri" ruhet vetëm roveri që e konfirmon nota zyrtare e ESA-s.
- **Vazhdim pas çdo sesioni:** Kaggle e ndal sesionin pas 12 orësh. Notebook punon 11 orë, ruan `gjate_best.npy` dhe `gjate_historia.npy`, dhe në ekzekutimin tjetër vazhdon aty ku mbeti.

**Rezultati (nota zyrtare e ESA-s): 2.5059 → 2.2326**
- **Ekzekutimi 1 (11 orë, 226 624 rovera):** 2.5059 → 2.3851 (pas 30 min) → 2.3396 (1 orë) → 2.3054 (1.5 orë) → **2.2326** (rreth 3.5 orë). Pas kësaj nota nuk ndryshoi më.
- **Ekzekutimi 2 (11 orë të tjera, vazhdoi nga 2.2326):** asnjë përmirësim. Gjithsej **463 744 rovera në 22 orë**.
- Në notebook-et 12-13 me CPU (~4 000 rovera) nota kishte ngecur në 2.5059. Me GPU dhe 100 herë më shumë rovera u gjet 2.2326.
- Ekzekutimi i dytë tregon që CMA-ES **konvergjoi**: 2.2326 është maja që arrin kjo metodë nga kjo pikënisje.

![gjate_grafiku](images/gjate_grafiku.png)

## Roveri final (notebook 17)
Me dy mjetet zyrtare të ESA-s shohim roverin 2.2326, jo vetëm notën e tij:
- `udp.pretty(x)`: nota në secilin nga 30 skenarët (6 harta × 5 skenarë). Nota zyrtare është mesatarja e tyre.
- `udp.plot(x)`: 4 format e roverit dhe rrugët e tij. Pika blu = nisja, pika portokalli = ku mbaroi roveri, diamanti i kuq = mostra.

![roveri_rruget](images/roveri_rruget.png)

![roveri_format](images/roveri_format.png)

## Bonus: LLM-ja si algoritëm i pestë (notebook 16)
**Pyetja:** a mund të shpikë një LLM (model i madh gjuhësor) një algoritëm optimizimi më të mirë se algoritmet klasike?

LLM-së (Claude) i dhashë përshkrimin e problemit dhe çka kisha provuar (prompt-i i plotë është në notebook). Ajo propozoi **"Evolucion me blloqe dhe hap adaptiv"**: çdo rover i ri ndryshon vetëm format ose vetëm rrjetin (10% të numrave), dhe hapi i secilit bllok rritet ×1.5 kur ka sukses e zvogëlohet ×0.9 kur nuk ka.

**Krahasimi:** të 5 algoritmet nga roveri shembull i ESA-s (7.98), me 1 000 vlerësime secili në GPU. Nota finale e secilit u kontrollua me ESA.

| Algoritmi | Nota ESA pas 1 000 vlerësimeve |
|---|---|
| Algoritmi gjenetik | **3.085** |
| Hill Climbing | 3.285 |
| CMA-ES | 3.624 |
| Algoritmi i LLM-së | 7.129 |
| Random Search | 7.984 (pa përmirësim) |

![krahasimi_llm](images/krahasimi_llm.png)

**Çka mësuam:**
- Algoritmi i LLM-së humbi qartë. Ai ndryshon shumë pak numra njëherësh dhe e zvogëlon hapin pas çdo gjenerate pa sukses. Meqë përmirësimet janë të rralla, hapi u bë shumë i vogël dhe kërkimi pothuajse ndaloi pas rreth 100 vlerësimeve. Hill Climbing ynë ndryshon të gjithë 19 126 numrat me hap fiks 0.02.
- Ideja e LLM-së dukej logjike në letër, por vetëm eksperimenti tregoi që nuk funksionon për këtë problem. Propozimet e LLM-së duhet testuar si çdo algoritëm tjetër.
- Me 1 000 vlerësime nga 7.98 fitoi algoritmi gjenetik, ndërsa me ~40 vlerësime nga 4.618 (krahasimi head to head) fitoi Hill Climbing. Pra algoritmi më i mirë varet nga buxheti dhe nga pikënisja.

## Si ekzekutohet
1. Në Kaggle krijo 2 dataset-e: `morphing-rovers-kodi` (`src/algoritmet.py`, `src/pergatitja.py`, `src/simulimi_gpu.py`) dhe `morphing-rovers-checkpoints` (fajllat `.npy`).
2. Hape notebook-un, Internet = On, dhe shto të dy dataset-et me **Add Input**.
3. Për notebook-et 14, 15 dhe 16: Accelerator = **GPU T4 x2**. Notebook 17 nuk ka nevojë për GPU.
4. Kutia e parë shkarkon kodin e ESA-s dhe rregullon dy gabime të vogla me 1 rresht: `pergatit_esa()` nga `src/pergatitja.py`.
5. Për ekzekutime të gjata: **Save Version → Save & Run All (Commit)**. Kaggle e ekzekuton në sfond, edhe me kompjuterin e mbyllur.

## Përfundimi
- Nota u ul nga **7.98 në 2.2326**, vetëm me resurset falas të Kaggle (CPU dhe GPU T4).
- Me pak vlerësime fiton algoritmi i thjeshtë (Hill Climbing); me shumë vlerësime fiton CMA-ES, sepse mëson drejtimin.
- Fitimi më i madh erdhi nga **shpejtimi i vlerësimit**: i njëjti CMA-ES që në CPU kishte ngecur në 2.5059, me GPU arriti në 2.2326.
- Për t'iu afruar rekordit 1.856 nuk mjafton më shumë kohë (ekzekutimi i dytë nuk solli përmirësim). Ide për më tej: kërkim nga disa rovera njëkohësisht, arkitektura të tjera të rrjetit (7 numrat e fundit), dhe përdorimi i të dy GPU-ve.

## Përdorimi i LLM
Gjatë projektit kam përdorur asistentin AI Claude (LLM) si ndihmë.

Për çka e kam përdorur:
- Për ta kuptuar problemin e ESA-s dhe kodin e tyre të vlerësimit
- Për planifikimin e punës hap pas hapi
- Për shkrimin dhe rregullimin e kodit Python (algoritmet, vlerësimi paralel, simulimi në GPU)
- Për shpjegimin e rezultateve dhe shkrimin e README-së
- Si "shpikës" i një algoritmi të ri, që e testova kundër 4 algoritmeve (notebook 16)

Çka kam bërë vetë:
- Ekzekutimin e të gjitha eksperimenteve në Kaggle (17 notebook-e, mbi 22 orë GPU)
- Krijimin e dataset-eve dhe organizimin e projektit në GitHub
- Kontrollin e rezultateve dhe vendimet se si të vazhdohet pas çdo hapi
- Kuptimin e algoritmeve dhe krahasimin e tyre

Të gjitha notat në këtë projekt janë llogaritur me funksionin zyrtar të ESA-s.
