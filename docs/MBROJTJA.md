# Përgatitja për mbrojtjen e projektit

Ky dokument shpjegon me fjalë të thjeshta çfarë bën projekti, pse u morën vendimet dhe si t'u përgjigjesh
pyetjeve të profesorit. Detajet teknike janë te [DECISIONS.md](DECISIONS.md) dhe te [README.md](../README.md).

---

## 0. Demoja para profesorit, hap pas hapi

Hap VS Code → *Terminal → New Terminal* (PowerShell). Kodi nuk ka nevojë për internet. Shkruaj:

```powershell
cd "C:\Users\Ritech\Documents\GitHub\Morphing Rovers\Morphing-Rovers"
```
(thonjëzat duhen, sepse emri i dosjes ka hapësira). Pastaj, sipas radhës:

| # | komanda | sa zgjat | çfarë del | çfarë thua |
|---|---|---|---|---|
| 1 | `.venv\Scripts\python scripts\check_submission.py` | ~20 s | `19133 genes ... all inside the bounds: True` dhe `official udp.fitness = 2.123711` | "Ky është skedari që dorëzojmë, i vlerësuar me funksionin zyrtar të ESA-s, jo me kodin tonë." |
| 2 | `.venv\Scripts\python scripts\rover_paths.py` | ~30 s | `fitness 2.123711, reached 27/30, form switches per run 25.1` | "Të njëjtat 30 udhëtime, tani të regjistruara hap pas hapi për figurat: 27 mostra nga 30." |
| 3 | `start docs\viewer\rover_viewer.html` | menjëherë | hapet faqja në shfletues | shih më poshtë |
| 4 | `.venv\Scripts\python -m pytest -q` | ~2 min | `220 passed` (warnings nga kodi zyrtar nuk janë gabime) | "Çdo algoritëm ka teste: Dijkstra dhe DP kundrejt brute force, rrjeti dhe shpejtësia kundrejt kodit zyrtar." |

Hapin 4 mund ta nisësh i pari dhe të flasësh ndërkohë që punon.

**Në faqen interaktive** (hapet te harta 3, skenari 2, kalimi i kanionit):
- **Play** ose tasti **Space**: roveri ecën; ngjyra e vijës = forma aktive. Shiritat djathtas tregojnë sa shpejt
  do të ecte secila nga 4 format në atë hap (★ = më e shpejta).
- **G** (ose kutia "compare with the starting solution"): shfaqet roveri gri i zgjidhjes fillestare (maska të gjitha 1, 2.685).
  Ai mbetet shumë prapa: kjo tregon me sy sa vlejnë format.
- **N / P**: skenari tjetër / i mëparshëm; **← / →** një hap (me Shift 10 hapa); **Home / End** fillimi / fundi.
- Në listë zgjidh **map 5 · scenario 5** dhe shko në fund: këtu roveri e merr mostrën që ndodhet 1.6 px jashtë
  zonës së lejuar (Vendimi 19). Në fund të listës janë 12 skenarë të rinj, që zgjidhja nuk i ka parë kurrë.

**Nëse diçka nuk punon:**
- `python` hap Microsoft Store ose thotë "not found": përdor gjithmonë `.venv\Scripts\python`, jo `python`.
- "cannot find path": nuk je në dosjen e projektit, përsërit komandën `cd` me thonjëza.
- Faqja nuk hapet me `start`: hap File Explorer → `docs\viewer` → kliko dy herë `rover_viewer.html`.

**Fitness-i me fjalë të thjeshta.** Për çdo skenar: `(hapat që u deshën / hapat minimalë) × (1 + distanca e mbetur /
distanca fillestare)`. Hapat minimalë = vija e drejtë me shpejtësi maksimale (11 px për hap). Nëse roveri
arrin, distanca e mbetur është pothuajse 0 (≤ 6 px) dhe mbetet vetëm sa herë më i ngadaltë ishte se ideali. Fitness-i është
mesatarja mbi 30 skenarët; **më i vogël = më mirë**, 1.0 do të ishte perfekt (i pamundur në praktikë).
Krahasimi: rover i rastësishëm 9.36, shembulli i ESA-s 7.985, zgjidhja fillestare jonë 2.685, **ne 2.1237**:
mesatarisht roveri ynë është rreth 2 herë më i ngadaltë se një vijë e drejtë me shpejtësi maksimale.

---

## 1. Problemi me dy fjali
Kemi 30 rovera në 6 harta të Marsit. Duhet të dizajnojmë **një** rover (4 forma + një rrjet neural që e drejton)
që secila kopje e tij të arrijë mostrën e vet sa më shpejt. Rezultati matet me
`f = (T / T_min) · (1 + d/d0)`, mesatarisht mbi 30 skenarë: 1.0 do të ishte perfekt.

**Pse është e vështirë?** Vektori ka 19 133 numra, simulimi është kuti e zezë (pa gradient), një vlerësim
zgjat ~9–29 sekonda, dhe pothuajse çdo vektor i rastësishëm është i padobishëm (random search jep 9.36).

---

## 2. Rruga jonë, hap pas hapi

| hapi | ideja me fjalë të thjeshta | rezultati |
|---|---|---|
| 1. Kontrollues me dorë | Shkruajmë vetë peshat e rrjetit: një "tel" neuronesh e kthen roverin drejt mostrës (kontrollues proporcional). | 7.985 → **2.685** |
| 2. Velocity k-means | Format duhet t'i ngjajnë terrenit. Mbledhim copa terreni 11×11 përgjatë rrugëve dhe i grupojmë në 4 grupe (k-means, por "distanca" është funksioni zyrtar i shpejtësisë). | **2.228** |
| 3. (1+1)-ES mbi surrogatin | Përmirësojmë format direkt për "kohën e udhëtimit" pa simuluar. | **2.207** |
| 4. Simulator i shpejtë + prag θ | Kuptuam që roveri humbet kohë pas çdo ndërrimi forme (cooldown 8 hapa). Ndërtuam një simulator 1-D 75× më të shpejtë dhe rregullin "ndërro formë vetëm kur je i ngadaltë". | **2.167** |
| 5. Akordim zyrtar (multi-fidelity) | 6 parametra (θ, fitimi i drejtimit, shkalla e çdo maske) me simulatorin zyrtar. | **2.140** |
| 6. Kufijtë (Dijkstra, DP) | Sa mund të fitojmë akoma? Dijkstra: me drejtim më të zgjuar 1.887; DP: me kohë optimale ndërrimi 1.835. | analizë |
| 7. Imitim (DAgger) / politikë me veçori të rastësishme | Provuam t'i mësojmë rrjetit drejtimin dhe ndërrimin nga terreni. Nuk e kaluan 2.140 — rezultat negativ i dokumentuar. | 2.19 / 2.17 |
| 8. ES direkt në objektivin zyrtar | 44 parametra (θ, fitimi, 4 shkallë maskash, 38 pesha të daljes), kërkim i gjatë me simulatorin zyrtar mbi të 30 skenarët. | 2.1393 |
| 9. Pista nga rruga reale + zonë besimi | Simulatori i shpejtë vetëm afër zgjidhjes, çdo hap verifikohet zyrtarisht (Vendimet 12–13). Asnjë hap nuk u pranua. | negativ |
| 10. Matja e ashpërsisë | Ndryshim 0.01 % i gjeneve e lëviz rezultatin 0.002–0.003: funksioni është "shkallë" shumë e imët. | shpjegon pse |
| 11. Parashikimi përpara (look-ahead) | Ndërrim vetëm kur forma e re është më e mirë edhe 32 px përpara: −10 % në simulatorin e shpejtë, por rrjeti nuk e llogarit dot me lexim linear (Vendimi 14). | punë e ardhshme |
| 12. Ablacion + ndjeshmëri | Fikim një komponent në kohë: format +0.55, ndërrimi +0.38, koha e ndërrimit +0.08; lexuesi me veçori të rastësishme 0. Zgjidhja është një "gropë" e ngushtë: 0.5–1 % ndryshim i fitimit kushton 0.01–0.03; 300 pika të rastësishme përreth japin 2.177 ± 0.0085, pra 2.139 (4.4 σ) nuk është vetëm fat (Vendimi 17). | çfarë ka rëndësi |
| 13. Drejtim në fund (terminal guidance) | Afër mostrës roveri synon 14° anash saj dhe mbërrin me një kthesë, jo drejt. Kështu mbledh mostrën e hartës 5/5, që ndodhet 1.6 px jashtë zonës së lejuar (Vendimi 19). | 2.1253 |
| 14. Skenarë të rinj (held-out) | 60 skenarë të rinj në të njëjtat harta, kurrë të përdorur për akordim. Hapat strukturorë (GA + θ) japin po aq fitim; akordimi i fundit dhe drejtimi në fund jo (Vendimi 20). | sa është aftësi, sa përshtatje |
| 15. Pragu θ afër fundit | Provuam që afër mostrës roveri të ndërrojë formë më rrallë ose më shpesh. Të dyja ishin më keq; θ konstant mbetet zgjidhja e duhur (Vendimi 21). | negativ |
| 16. ES i dytë zyrtar | Pas rregullit të ri, të njëjtët 44 parametra u akorduan sërish 60 min me simulatorin zyrtar (Vendimi 22). Në skenarët e rinj nuk ndryshon asgjë: është përshtatje me 30 skenarët. | **2.1237** (dorëzuar) |
| 17. ES i tretë zyrtar | I njëjti kërkim edhe 120 min me hap më të vogël (σ 0.3), 1 448 vlerësime: asnjë përmirësim. Rreth kësaj pike ES-ja nuk gjen më hap më të mirë. | negativ, mbetet 2.1237 |
| 18. Pamjet | Regjistrimi i çdo udhëtimi zyrtar hap pas hapi: figura, animacione, faqe interaktive (pyetjet 21, 23, 24). | shpjegon dhe zbuloi Vendimin 19 |

---

## 3. Algoritmet — çfarë duhet të dish për secilin

### Random search (baseline)
- **Ideja:** provo vektorë të rastësishëm, mbaj më të mirin.
- **Kompleksiteti:** O(E · S · T · c) kohë, O(n) memorie (E vlerësime, S skenarë, T ≤ 500 hapa, c = kosto e një kalimi të rrjetit).
- **Pse dështon:** në 19 133 dimensione zona e mirë është shumë e vogël.

### Kontrolluesi me dorë
- Hard-Tanh është funksioni identitet në [-1, 1], ndaj një neuron me peshë 1 thjesht e "kalon" sinjalin.
- `angle/π → h1[0] → h2[0] → h3[0] → out[1] = 4·angle/π` ⇒ roveri kthehet saktësisht me gabimin e këndit (max 45°).
- **Kompleksiteti:** O(n) për ta ndërtuar, pa kërkim.

### Velocity k-means
- **Hapi i caktimit:** çdo copë terreni i jepet formës që ka shpejtësinë më të madhe mbi të.
- **Hapi i përditësimit:** forma bëhet mesatarja e copave të veta.
- **Ndryshimi ynë:** mesatarja nuk e ul gjithmonë koston (funksioni i shpejtësisë nuk është distancë katrore)
  — një test e zbuloi këtë — prandaj ruajmë format më të mira të parë.
- **Kompleksiteti:** O(R · I · k · N · 121) kohë, O(k · N) memorie.

### (1+1)-ES me rregullin 1/5
- Një prind, një fëmijë = prind + zhurmë gaussiane. Nëse fëmija s'është më keq, zëvendëson prindin.
- σ rritet pas suksesit, zvogëlohet pas dështimit, që rreth 1 në 5 mutacione të jetë sukses (Rechenberg).
- **Kompleksiteti:** O(E · (n + kosto(f))) kohë, O(n) memorie.

### Algoritmi gjenetik
- Popullatë 16, elitizëm 2, seleksion me turne (3), crossover uniform, mutacion gaussian 10 %.
- **Kompleksiteti:** O(G · P · (n + kosto(f))) kohë, O(P · n) memorie.

### Simulatori i shpejtë 1-D
- Terreni përgjatë rrugës llogaritet një herë; pastaj "riluajmë" rregullat zyrtare (shpejtësia, ndërrimi,
  cooldown) me numpy. ~120 ms në vend të ~9 s.
- **Kufizimi:** simulimi zyrtar është kaotik (shpejtësia ndryshon shumë nga një piksel te tjetri), kështu që
  surrogati gabon ~0.06 për skenar. Përmirësimet e vogla duhen verifikuar me simulatorin zyrtar.

### Dijkstra (kufiri i drejtimit)
- Rrjetë pikash çdo 8 px rreth vijës, 8 drejtime; kosto = gjatësia / (11 · shpejtësia më e mirë në atë drejtim).
- Heap binar ⇒ O((V + E) log V). Testuar kundrejt brute force.

### Programimi dinamik (kufiri i ndërrimit të formave)
- Gjendja (piksel, forma, cooldown). Roveri ecën vetëm përpara ⇒ graf aciklik ⇒ mbushim tabelën nga fundi.
- O(L · k · 9) kohë dhe memorie. Testuar kundrejt brute force mbi të gjitha sekuencat e vendimeve.

### DAgger (imitim)
- Rrjeti mëson të imitojë orakullin Dijkstra; pas çdo raundi rrjeti drejton vetë dhe orakulli etiketon gjendjet e reja.
- **Pse nuk funksionoi:** orakulli ndjek një plan global, rrjeti sheh vetëm 89×89 piksele përreth.

### Zona e besimit (trust region)
- **Ideja:** modelin e lirë (simulatorin e shpejtë) e besojmë vetëm brenda një "kutie" me rreze r rreth
  zgjidhjes. Gjejmë më të mirën brenda kutisë, e verifikojmë me simulatorin zyrtar: nëse është vërtet më mirë
  e pranojmë (dhe e zgjerojmë r kur modeli parashikoi mirë), përndryshe e përgjysmojmë r.
- **Garancia:** rezultati nuk bëhet kurrë më keq se fillimi, sepse pranohen vetëm përmirësime të verifikuara.
- **Kompleksiteti për raund:** rindërtimi i pistave O(S·(T·c + L/res)) + 80 vlerësime të modelit + 1 zyrtar.
- **Pse nuk funksionoi këtu:** funksioni zyrtar ndryshon në mënyrë të paparashikueshme edhe me 0.01 %
  ndryshim, kështu që asnjë model lokal nuk e parashikon dot (Vendimi 13).

---

## 4. Pyetje të mundshme dhe përgjigje

1. **Pse nuk përdorët gradient descent për gjithë rrjetin?**
   Simulimi ka `argmax`, pragje, rrumbullakim pozicioni dhe rrotullim imazhi: nuk ka gradient të dobishëm
   për objektivin. E përdorëm vetëm në imitim, ku objektivi (MSE) është i diferencueshëm.
2. **Pse (1+1)-ES dhe jo CMA-ES?**
   CMA-ES mban një matricë kovariance n×n: për 485 gjene ~235 000 numra dhe O(n²) për çdo mostër. (1+1)-ES
   është O(n), i thjeshtë dhe me rregullin 1/5 e përshtat vetë hapin.
3. **Çfarë është multi-fidelity?**
   Kërkimi i përafërt në një model të lirë (simulatori i shpejtë), akordimi përfundimtar në modelin e saktë
   (simulatori zyrtar) me pak parametra.
4. **Pse rezultati i simulatorit të shpejtë dhe ai zyrtar ndryshojnë?**
   Kaos: pozicioni rrumbullakohet në piksel dhe shpejtësia ndryshon shumë mes pikselëve fqinjë; një diferencë
   e vogël në një hap i zhvendos të gjitha hapat pasues.
5. **Sa larg jeni nga optimumi?**
   Nuk e dimë optimumin, por kemi kufij: pa cooldown dhe me vijë të drejtë 1.50; me Dijkstra pa cooldown 1.28.
   Humbjet kryesore janë cooldown-i dhe drejtimi rreth terrenit të ngadaltë.
6. **Cila pjesë është ideja juaj?**
   Velocity k-means me ruajtjen e më të mirës, simulatori i shpejtë 1-D me pista nga rruga reale, politika e
   ndërrimit me prag të "lidhur" në rrjet, kufijtë me Dijkstra dhe DP, dhe skema multi-fidelity.
7. **Si e dini që kodi është korrekt?**
   Testet: struktura e kromozomit kundrejt rrjetit zyrtar, funksioni i shpejtësisë kundrejt atij zyrtar,
   Dijkstra dhe DP kundrejt brute force, optimizuesit mbi funksionin sferë: 220 teste
   (`.venv\Scripts\python -m pytest -q`). Dhe rezultati përfundimtar nuk vjen nga kodi ynë: skedari i dorëzimit
   vlerësohet me `udp.fitness` zyrtar (`scripts\check_submission.py` → 2.123711).
8. **Pse roveri nuk i arrin 3 mostra?**
   Të tria kanë rrugë shumë të gjata (T_min > 200 hapa): me shpejtësi mesatare ~0.6 nuk mjaftojnë 500 hapat.
   Më parë humbnim edhe një të katërt (harta 5, skenari 5), që është rast i veçantë: mostra ndodhet 1.6 piksel
   *jashtë* zonës që kodi zyrtar e lejon (x ≤ 2748). Kodi kontrollon "doli nga harta?" para "arriti mostrën?",
   kështu që roveri duhet të ndalet në një rrip prej ~4.4 pikselësh. Roveri ynë arrinte 2.2 piksel nga mostra,
   por në anën e gabuar të kufirit. Tani e mbledhim me drejtimin në fund (pyetja 20, Vendimi 19).
9. **Si e gjetët këtë?**
   Duke krahasuar distancën përfundimtare (2.2 px, pra brenda rrezes 6 px) me rezultatin zyrtar ("nuk arriti"),
   dhe pastaj duke lexuar rendin e kontrolleve në `run_single_scenario` dhe kufijtë e hartës.
10. **Pse nuk e optimizuat gjithçka me simulatorin e shpejtë, kur ai është 75× më i shpejtë?**
    E provuam (Vendimi 12). Pistat nga rruga reale (terren çdo 0.25 px) e japin rezultatin zyrtar pothuajse
    saktë në zgjidhjen tonë (2.1390 kundrejt 2.1403). Por kur ES-i i ndryshon format, rezultati i shpejtë bie
    në 2.111 ndërsa ai zyrtar rritet në 2.184. Arsyeja: pistat janë regjistruar për *një* trajektore. Kur
    ndryshojnë shpejtësitë, roveri shkel piksele të tjera dhe surrogati nuk e njeh më terrenin. Optimizuesi
    shkon pikërisht atje ku surrogati gabon. Prandaj çdo ndryshim përfundimtar u verifikua me simulatorin zyrtar.
11. **Ku humbet roveri më shumë kohë dhe pse nuk e rregulluat?**
    Te koha e ndërrimit të formës. Kodi zyrtar vendos *cilën* formë merr roveri (më të mirën për terrenin nën të);
    rrjeti vendos vetëm *kur*. Nëse roveri do të shihte ~32 px përpara dhe do të ndërronte vetëm kur forma e re
    është më e shpejtë edhe aty, rezultati do të binte nga 2.153 në 1.934 (−10 %, Vendimi 14). Pamja e rrjetit
    (±44 px) e përmban këtë terren, por për ta përdorur rrjeti duhet të llogarisë shpejtësinë e *secilës* formë
    mbi terrenin përpara, një funksion jolinear në një pamje që nuk rrotullohet me roverin. E testuam: rregullat
    që një lexim linear mund t'i realizojë nuk fitojnë asgjë (2.13–2.16). Kjo mbetet punë për të ardhmen.
12. **Si e dini që (1+1)-ES është më i mirë se GA dhe se kërkimi i rastësishëm, dhe jo thjesht me fat?**
    E ekzekutuam secilën metodë 10 herë me seed të ndryshëm (Vendimi 15). ES: 2.1139 ± 0.0037, GA: 2.1320 ± 0.0052,
    kërkimi i rastësishëm 2.1382 (nuk përmirësohet kurrë). Testi Mann-Whitney (me renditje, pa supozuar
    shpërndarje normale) jep p = 1.1·10⁻⁵ për çdo çift. Kjo është vlera më e vogël e mundshme me 10 + 10
    ekzekutime, pra në çdo ekzekutim ES < GA < random. Shpërndarjen e saktë të U-së e llogarisim me programim
    dinamik (rekurenca mbi vlerën më të madhe), jo duke provuar 184 756 ndarje. Testin e kemi shkruar vetë (`src/stats.py`); me barazime (ties) provojmë të gjitha ndarjet,
    pa barazime përdorim programimin dinamik.
13. **ES-ja juaj ndalet pas ~500 vlerësimeve. Pse nuk e rinisni hapin σ?**
    E provuam: kur σ bie nën 5 % të vlerës fillestare e rikthejmë (restart). Në funksionin test Rastrigin
    kjo e nxjerr ES-in nga minimumet lokale (mesatarja 44.8 → 34.4). Në problemin tonë ishte pak më keq
    (2.1196 kundrejt 2.1139, p = 0.029 me 10 ekzekutime): peizazhi është "i ashpër" dhe hapat e mëdhenj pas rinisjes
    largohen nga zona e mirë. Ruajtëm opsionin, por nuk e përdorim.
14. **Si e përshpejtuat simulatorin e shpejtë?**
    Duke matur ku shkon koha: 95 % ishte te funksioni i shpejtësisë, që në çdo vlerësim normalizonte rreth
    50 000 copa terreni, edhe pse terreni nuk ndryshon kurrë, vetëm format. E ndamë llogaritjen në pjesën
    që varet vetëm nga terreni (llogaritet një herë dhe ruhet) dhe pjesën që varet nga format (prodhimet
    skalare). Rezultati: 81 ms → 30 ms për vlerësim, me numra identikë (e verifikon një test). Pastaj cikli
    i simulimit punon me lista Python në vend të skalarëve numpy (të cilët janë disa herë më të ngadaltë për
    veprime të vetme): 32 ms → 23 ms, përsëri me rezultate identike.
15. **Pse nuk i bëtë format simetrike, që shpejtësia të mos varej nga drejtimi?**
    E provuam (Vendimi 16). Një maskë radiale ka vetëm 20 vlera (një për çdo distancë nga qendra), pra
    81 gjene për 4 forma dhe θ. Format radiale më të mira japin 2.293 kundrejt 2.153: format tona janë të mira
    pikërisht sepse janë të drejtuara sipas terrenit. Për më tepër, një formë radiale del më e mira në 78 % të
    terrenit, kështu që ndërrimi nuk ka më vlerë dhe parashikimi përpara nuk fiton asgjë.
16. **Cilat janë kufizimet e rezultateve tuaja?**
    (README, seksioni 6.) (a) Kufijtë 1.835 dhe 1.887 janë të saktë *brenda modelit* (forma të fiksuara, rruga
    në rrjetin e pikselëve, rregullat zyrtare të ndërrimit); nuk vërtetojnë që asnjë kontrollues tjetër nuk mund
    të shkojë më poshtë. (b) Simulatori i shpejtë ndjek një rrugë të fiksuar, ndërsa roveri i vërtetë kthehet;
    prandaj krahasimet e metodave në 4.2 janë krahasime mbi surrogatin, nga një pikë fillestare dhe me një buxhet.
    (c) Gara vlerëson pikërisht 30 skenarët ku e akorduam zgjidhjen, pra 2.1237 nuk është vlerësim për
    skenarë të rinj (pyetja 22). (d) Mostrat janë të vogla (18 drejtime, 10 seed-e): p-vlerat janë të sakta, por madhësia e efektit
    ka pasiguri. (e) Kohët janë matur në një laptop; krahasojmë *pjerrësitë* me teorinë, jo sekondat.
17. **Cila pjesë e zgjidhjes kontribuon më shumë?**
    E matëm me një studim ablacioni (Vendimi 17, `scripts/ablation.py`): nisemi nga zgjidhja finale dhe
    fikim *një* komponent, gjithçka tjetër e pandryshuar. Pa format e kërkuara (maska të gjitha 1): 2.684
    (+0.55); pa ndërrim forme fare: 2.523 (+0.38); ndërrim sa herë lejohet, pa prag: 2.217 (+0.08); fitimi i
    drejtimit ×2 ose ×0.5: +0.07 / +0.04. Pra format janë pjesa më e rëndësishme, pastaj vetë ndërrimi, pastaj
    *koha* e ndërrimit. Gjetëm edhe diçka të ndershme për ta thënë: lexuesi me veçori të rastësishme
    (Vendimi 9), edhe pse ishte pjesë e kërkimit final, nuk ka asnjë efekt (pesha |w|₁ = 0.01, rezultati
    identik pa të). Përmirësimi i fundit erdhi nga θ, fitimi dhe shkallët e maskave.
    Për skenarë të veçantë pamja është e përzier: ndërrimi i formës ka më shumë rëndësi në hartat 3–5 (deri në
    +1.57 në hartën 5/4), por pa ndërrim roveri del *më mirë* në 6 nga 30 skenarë, dhe rregulli "ndërro sa herë
    lejohet" e mbledh mostrën e hartës 5/5 që ne e humbisnim para Vendimit 19. Një kromozom i vetëm duhet të shërbejë për të 30
    skenarët, prandaj zgjidhja jonë është kompromisi më i mirë, jo rregulli më i mirë për çdo skenar.
18. **A është rezultati juaj i qëndrueshëm?**
    Është i saktë: 30 skenarët janë fiks dhe simulimi është determinist, kështu që kushdo që e ekzekuton merr
    2.123711 (`scripts\check_submission.py`). Por nuk është i "gjerë". Këtë e matëm te zgjidhja 2.139 (para
    Vendimit 19, i cili ndryshon vetëm fundin e rrugës), duke lëvizur një parametër në kohë (`scripts/sensitivity.py`).
    Për θ ka një luginë të vërtetë (≈ 2.145 rreth vlerës sonë), por për fitimin e drejtimit një ndryshim prej
    vetëm 2 % jep 2.172. Pra ES-ja zgjodhi një "gropë" të ngushtë mes qindra vlerësimeve të zhurmshme. Kjo
    është arsyeja pse nuk pretendojmë që zgjidhja do të jepte 2.139 në harta të tjera, dhe pse asnjë model
    lokal nuk mund ta përmirësonte më: çdo hap në çdo drejtim del nga gropa.
    *A ishte thjesht fat?* Jo vetëm: 300 pika të rastësishme përreth japin 2.177 ± 0.0085. Sipas statistikës
    së renditjes, më e mira nga 750 tërheqje të pavarura do të ishte rreth 2.150 (modeli u verifikua: më e mira
    nga 300 pikat ishte 2.153, parashikimi 2.152), ndërsa ne kemi 2.139 (4.4 σ nën mesataren). Pra ES-ja ndoqi strukturë të vërtetë (luginën e θ), jo vetëm fatin.
19. **A keni kod të përsëritur? Si e dini që pastrimi nuk ndryshoi rezultatet?**
    Bëmë një rishikim të kodit (Vendimi 18) me skripta të vogla që kërkojnë kod të përsëritur, funksione që
    nuk thirren kurrë dhe importe të papërdorura. Gjetëm katër përsëritje: kufijtë e maskave (5 kopje, tani
    `layout.clip_masks`), cikli i ES-së brenda `refine_es` (tani thërret `optimizers.one_plus_one_es`), cikli
    i simulimit të shpejtë në tre vende (tani një cikël me parametrin `gate`) dhe leximi i skedarëve në 11
    skripta (tani `fastsim.load_tracks`, që e mbyll skedarin). Rregulli ynë: një ndryshim mbahet vetëm nëse
    jep *saktësisht* të njëjtat numra. E kontrolluam me teste që krahasojnë versionin e vjetër me të riun
    (p.sh. 1 300 simulime pa asnjë ndryshim, dhe `dp_bound.py` jep përsëri 2.153 / 1.835). Në të njëjtin
    rishikim simulatori i shpejtë u bë 32 → 23 ms, ndërsa një ide tjetër (të gjitha pistat në një thirrje)
    u refuzua sepse ishte më e ngadaltë.
20. **Çfarë është "terminal guidance" (drejtimi në fund) dhe pse funksionon?**
    Figurat e reja treguan saktë si e humbnim mostrën e hartës 5/5: në hapin 423 roveri ishte 6.77 px larg
    (rrezja është 6 px), hapi tjetër e çoi 2.15 px larg, por përtej kufirit (x = 2748.67 > 2748). Në vijë të
    drejtë, pjesa që është njëkohësisht brenda rrezes dhe brenda kufirit është vetëm ~2.3 px e gjatë, më pak se
    një hap. Prandaj afër mostrës roveri duhet të synojë pak *anash* saj dhe të mbërrijë me kthesë. Rrjeti e di
    që është afër vetëm nga hyrja d/d0 (distanca e mbetur pjesëtuar me distancën fillestare). Një neuron i lirë
    i shtresës 1 llogarit `near = hardtanh(100 (r − d/d0))` (−1 larg, +1 afër) dhe i shton telit të këndit
    `c · (near + 1)/2`. Kontrolluesi proporcional e çon daljen në 0, pra mban drejtimin `offset` gradë anash
    mostrës. Larg mostrës rrjeti mbetet identik (e kontrollon një test).
    Zgjodhëm r dhe offset me një rrjetë në dy faza: së pari vetëm harta 5/5 (e lirë), pastaj kandidatët që e
    mbledhin mostrën mbi të 30 skenarët. Rezultati është sistematik, jo fat: çdo offset nga −8° deri −25° e mbledh
    mostrën, çdo offset pozitiv e humbet (kufiri është në të djathtë të rrugës). Më e mira (r = 0.008, −14°):
    **2.1393 → 2.1253**, 27 nga 30 mostra, asnjë skenar më keq (pastaj ES-ja e dytë zyrtare: 2.1237). 0.0131 e fitimit vjen nga mostra e hartës 5/5
    (e qëndrueshme); 0.0008 e fundit nga një hap më pak në tri harta të tjera (zgjedhur mes 42 pikave, pra më
    pak e sigurt). Analizat e Vendimit 17 u bënë mbi zgjidhjen 2.139; rregulli ndryshon vetëm 1.8 % të fundit
    të çdo rruge, prandaj përfundimet e tyre mbeten.
21. **Si i bëtë figurat dhe animacionin e roverit? A janë rrugët e vërteta?**
    Po. Simulatori zyrtar ka klasën `Record`, që brenda `run_single_scenario` ruan në çdo hap pozicionin,
    formën aktive dhe shpejtësinë. `src/trajectories.py` vetëm i mbledh këto lista; simulimi është kodi zyrtar i
    pandryshuar, prandaj mesatarja e rezultateve të regjistruara është saktësisht fitness-i zyrtar (një test e
    kontrollon për një skenar). Nga këto rrugë bëjmë figurën me 30 skenarët (`scripts/rover_paths.py`),
    animacionet GIF (`scripts/rover_animation.py`) dhe faqen interaktive `docs/viewer/rover_viewer.html`
    (hape në shfletues, zgjidh skenarin, shtyp Play). Në fund të listës janë edhe 12 skenarë të rinj
    ("new scenarios (never tuned on)"), ku roveri shihet në rrugë që nuk i ka parë kurrë gjatë akordimit. Pikërisht animacioni i hartës 5/5 na tregoi që rrugëtimi
    mbaronte në hapin 424 dhe jo në 500, gjë që çoi te Vendimi 19.
22. **A do të funksiononte zgjidhja juaj edhe në skenarë të tjerë?**
    E matëm (Vendimi 20, `scripts/heldout_study.py`). Krijuam 60 skenarë të rinj në të njëjtat 6 harta (vend uljeje
    dhe mostër të rastësishme) dhe i ekzekutuam me simulatorin zyrtar të pandryshuar: shkruajmë pozicionet e
    reja në tabelën e skenarëve, ekzekutojmë `run_single_scenario` dhe e kthejmë tabelën si ishte. Pastaj
    krahasuam çdo hap të zgjidhjes skenar për skenar:
    - GA me simulatorin e shpejtë (θ + format): fiton po aq edhe në skenarët e rinj (−0.046 ± 0.017).
    - Akordimi zyrtar me 6 parametra: rreth gjysmën (−0.014 ± 0.007 kundrejt −0.027).
    - Format k-means: një të tretën (−0.15 kundrejt −0.46), dhe në 31 nga 60 skenarë janë më keq.
    - ES-ja e gjatë zyrtare dhe drejtimi në fund: asgjë (drejtimi në fund nuk ndryshoi asnjë nga 60 skenarët).
    Me testin e shenjës (`stats.sign_test_p`, i saktë: numërojmë skenarët më mirë/më keq) vetëm hapi GA i bën
    *shumicën* e skenarëve të rinj më të mirë (39 më mirë, 19 më keq, p = 0.012); format k-means dhe akordimi
    fitojnë mesatarisht nga pak skenarë me fitim të madh.
    Përfundimi i ndershëm: hapat e bazuar në strukturë janë aftësi e vërtetë e roverit; përmirësimet e fundit,
    në shifrën e katërt dhe në mostrën te kufiri, janë përshtatje me 30 skenarët zyrtarë. Për garën ato numërojnë
    (ajo vlerëson pikërisht këta 30), por nuk pretendojmë se e bëjnë roverin më të mirë në përgjithësi.
23. **Sa shpesh është roveri në formën e tij më të shpejtë? Pse jo gjithmonë?**
    E matëm në të 30 udhëtimet zyrtare (`scripts/form_speeds.py`; gjatë regjistrimit ruajmë shpejtësinë e
    *të 4 formave* në çdo hap). Nga 8 958 hapa, roveri është në formën më të shpejtë në **44.6 %**. Shpejtësia e
    humbur ndahet kështu:
    - **73 %** në hapat kur ndërrimi është i *ndaluar* nga cooldown-i (8 hapa pas çdo ndërrimi). Këtë e
      vendos rregulli zyrtar, jo rrjeti ynë.
    - **17 %** në hapin kur roveri ndërron (kodi zyrtar e llogarit shpejtësinë para ndërrimit).
    - **10 %** kur ndërrimi lejohej, por rrjeti zgjodhi të mos ndërronte (pragu θ).
    Pra pjesa më e madhe e humbjes nuk varet nga vendimi ynë. Nga 753 ndërrime, **64 %** e paguan veten (forma
    e re ishte më e shpejtë gjatë kohës që roveri qëndroi në të), 36 % jo. Ato të gabuarat kushtojnë rreth 0.06
    nga shpejtësia për hap, që përputhet me ~10 % që do të fitonte parashikimi përpara (pyetja 11, Vendimi 14).
24. **Pse bëtë faqen interaktive? Çfarë tregon që figurat nuk e tregojnë?**
    Figura tregon vetëm rrugën; faqja tregon *çdo hap*: formën aktive, shpejtësinë e secilës formë (★ = më e
    shpejta), distancën deri te mostra, numrin e ndërrimeve dhe sa hapa roveri ka qenë në formën më të
    shpejtë deri atje. Ajo është HTML + JavaScript pa
    librari, punon pa internet, dhe të dhënat vijnë nga simulatori zyrtar (pyetja 21). Krahasimi me zgjidhjen
    fillestare (tasti G) e tregon me sy fitimin: në hartën 3/2 roveri ynë arrin në 186 hapa, ai fillestar në
    280. Në 12 skenarët e rinj diferenca është më e vogël dhe e përzier (mesatarisht 1.87 kundrejt 1.97, ne
    më mirë në 6 nga 12), që është i njëjti përfundim si te pyetja 22.
25. **Çfarë do të bënit me më shumë kohë?**
    (a) Një rrjet që llogarit shpejtësinë e secilës formë mbi terrenin përpara, që ndërrimi të bëhet vetëm kur
    paguan (deri në −10 %, Vendimi 14). (b) Drejtim që shmang terrenin e ngadaltë (kufiri Dijkstra 1.887 tregon
    hapësirë). (c) Akordim mbi më shumë skenarë (p.sh. 30 zyrtarë + 60 të rinj), që përmirësimet të jenë aftësi
    dhe jo përshtatje me 30 skenarët.
