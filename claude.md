# CLAUDE.md — контекст проєкту

## Про проєкт
Магістерська робота: «Метод моделювання структурних властивостей великих графів даних».
Мова спілкування і коментарів: українська.

**Редакція 2 плану (Plan_magisterskoi_roboty_v2.docx, зауваження керівника):** центр роботи —
**виявлення закономірностей** у структурі графів за характеристиками й метриками та їх
моделювання. Семплінг — не мета, а складова: механізм компактного подання моделі й засіб
перевірки, що закономірності відтворено. Метод — три шари:
1. **Виявлення** — паспорт закономірностей Π(G) зі статистичною перевіркою (`pps.patterns`);
2. **Відтворення** — подання S_ρ методом **PPS (Property-Preserving Sampling)**;
3. **Оцінювання і зберігання** — HT-оцінки характеристик G, масштабні криві, CSR + різницеве кодування.

Закономірність (операційне означення): співвідношення між характеристиками, яке (а) виявляється
статистичною процедурою з критерієм прийняття, (б) відрізняється від нульової моделі, (в) має
параметри, які можна порівнювати між графами й між G та поданням. Висновок — не «так/ні», а
параметри з ДІ і accepted / rejected / inconclusive. Відхилена закономірність — теж результат
(γ не припускати наперед: Broido, Clauset, 2019).
Гіпотези: H1 — профіль розрізняє типи графів; H2 — закономірності стійкі або змінюються
передбачувано при зменшенні; H3 — J корекції на параметрах закономірностей (`pps_patterns`)
зменшує їх відхилення в поданні.

Ідея PPS (етапи): профілювання → стратифікований семплінг (страти — спільноти Лувена, див. «Ухвалені рішення») → ітеративна корекція за цільовою функцією → оцінювачі Горвіца–Томпсона → компактне зберігання (CSR + різницеве кодування).

Узагальнена відстань: D(G, S) = Σ λ_k · d_k(P_k(G), P_k(S)), кожна d_k нормована до [0, 1].
Властивості: degree, clustering, eff_diameter, communities, kcore, pagerank.

## Структура
- `src/pps/data.py` — завантаження графів SNAP (`load_edgelist`, `relabel=False` зберігає ID;
  `load_node_dates` — дати вузлів cit-*)
- `src/pps/corpus.py` + `configs/corpus.yaml` — корпус E9–E11: 12 графів SNAP із 6 доменів
  (+ web-NotreDame, roadNet-PA з `large: true`)
- `src/pps/patterns/` — шар 1 (паспорт Π(G)): `powerlaw_fit` (дискретний степеневий закон,
  k_min за KS, бутстреп-p, LR-тести проти exp/lognormal/з відсіканням), `smallworld` (σ, нуль
  G(n,m)), `clustering_degree` (C(k) ~ k^−α), `assort` (r з джекнайф-ДІ, k_nn ~ k^μ),
  `mesoscale` (Q, k-ядра, ущільнення m ~ n^a), `nulls` (erdos_renyi, configuration, edge_swap
  на numba; z-оцінки), `stats` (швидкі статистики через igraph), `passport` (каталог
  `PATTERNS`, `passport`, `passport_frame`, `verdict_table`, `passport_vector` для E11),
  `params` (`pattern_params` — швидкі θ(G) без нулів, 15 параметрів; `deviation`),
  `synthetic` (класи er, ba, hk, ws, lfr; k̄ ∈ [6, 16] спільний для всіх класів)
- `src/pps/estimation.py` також: `pattern_estimates` (E13) — γ, α, C_avg, r, μ за вузлами S
  з вагами 1/π (вузол несе d_i, t_i з G; r — за ребрами S з вагою w_i w_j)
- PPS-варіант `pps_patterns` (H3): J = KS(degree) + KS(clustering) + |Δr|/2 + min(1, |Δα|)
  (`correction.PATTERN_PROPERTIES`; без TV(страт), бо E4 показав, що вона зайва)
- `src/pps/metrics/` — `profile`, відстані, `compare_profiles` (готово, є тести).
  d_k: degree/clustering/kcore — KS; eff_diameter — |a−b|/max; communities — 1−NMI (Лувен)
  на спільних вузлах; pagerank — (1−Спірмен)/2 на спільних вузлах. D — середнє з вагами λ.
- `src/pps/samplers/` — базові RN, RE, RW, MHRW, FF (готово, є тести); реєстр `SAMPLERS`
- `src/pps/samplers/pps/` — PPS етапи 1–3: `profiling.py`, `stratified.py`, `correction.py`;
  варіанти для абляції: pps, pps_nocorr, pps_prop, pps_prop_nocorr, pps_degstrata, pps_t1
- `src/pps/estimation.py` — PPS етап 4: HT-оцінки n, m, d̄, трикутників, кластеризації,
  розподілу степенів; π: naive (√ρ), design (за схемою семплера; PPS — n_h/N_h), empirical
  (R пробних запусків, seed 10000+). Вузол S несе d_i і t_i з G.
- `src/pps/experiments/` — `run_baselines.py` (будь-які методи з `SAMPLERS`),
  `analyze.py` (зведення + тест Вілкоксона з поправкою Холма проти найкращого базового),
  `run_sensitivity.py` (E4), `run_estimators.py` (E5), `run_patterns.py` (E9 + E10 →
  `patterns.csv`, `nulls.csv`), `run_classify.py` (E11), `run_stability.py` (E12 + H3),
  `run_recovery.py` (E13)
- `docs/experiments.md` — план E1–E13 (E9–E13 — з редакції 2)
- `docs/practical_part.md` — **текст для практичної частини диплома**: після кожного
  експерименту доповнювати його результатами (таблиці з числами, висновки, обмеження)
- `configs/default.yaml` — ρ ∈ {1, 5, 10, 20, 30 %}, 20 запусків, датасети ca-GrQc, email-Enron, cit-HepPh
- `data/raw/` — завантажені датасети (у git не комітяться)

## Команди (Windows, PowerShell, активоване .venv)
- Тести: `pytest -q`
- Встановлення пакета: `pip install -e .`
- Датасети: `python scripts/download_data.py` (`--corpus` — корпус E9–E11, `--large` — великі)
- Базові методи: `python -m pps.experiments.run_baselines --jobs 4`
- Паспорти й нульові моделі: `python -m pps.experiments.run_patterns --jobs 2` (`--report`)

## Правила
- Семплери зберігають **оригінальні ID вузлів** (інакше порівняння PageRank і спільнот за спільними вузлами не працює). Не перенумеровувати вузли у вибірці.
- Єдиний інтерфейс семплера: `sample(G: nx.Graph, rho: float, seed: int) -> nx.Graph`.
- Усі випадкові операції — через `np.random.default_rng(seed)`, результати відтворювані.
- Граф неорієнтований, простий (без петель і кратних ребер).
- До кожної нової функції — тест у `tests/`. Перед завершенням завдання запускати `pytest -q`.
- Код: Python 3.10+, type hints, рядки до 100 символів (ruff).
- Нові залежності додавати в `requirements.txt` і повідомляти про це.
- Не комітити дані та великі файли результатів.

## Ухвалені рішення
- Бюджет ρ — за ребрами: |E_S| ≈ ρ·m для всіх методів. RE бере рівно round(ρ·m) ребер;
  RN/RW/MHRW/FF додають вузли в порядку відвідування, доки індукований підграф не має
  ≥ ρ·m ребер (інкрементний підрахунок замість бінарного пошуку).
- PPS: страти — **лише спільноти Лувена** (n_deg_bins=1), а не «спільнота × степінь».
  Причина (перевірено на ca-GrQc, 2026-12-03): квоти за степенем у G розпорошують вибірку,
  і в індукованому підграфі степені падають — D≈0.31 проти ≈0.13 у MHRW. Степінь
  перенесено в ціль корекції J; варіант зі стратами за степенем — `pps_degstrata` (абляція E3).
- PPS етап 2: локальне зростання (p_local=1) з турнірним вибором із фронту (tournament=3:
  з 3 кандидатів — вузол із найбільшою кількістю сусідів у S). Значення 3 підібрано на
  seed 42–43 при ρ=10 % — чутливість обов'язково показати в E4.
- PPS етап 3: ходи додати/вилучити/обміняти; J = KS(degree) + KS(clustering) + TV(частки
  страт), рівні ваги; степені й трикутники підтримуються інкрементно.

- PPS етап 4 (E5): ваги HT — пост-стратифікація «спільнота × степінь» (тип poststrat),
  а не страти семплера: n_h/N_h за спільнотами не прибирає зсув за степенем від турніру
  (d̄ +140 %), poststrat — прибирає (похибка ≈13 %). Увага: `get_profile` за замовчуванням має
  n_deg_bins=6, а `pps()` — 1; страти семплера = `get_profile(G, n_deg_bins=1)`.
- Паспорт (2026-12-07): пороги p = 0.1 (Clauset et al.), |z| > 2; z-оцінки C, r, Q, k_max —
  відносно нуль-моделей зі збереженням степенів (edge_swap основна, configuration — у E10);
  σ — відносно G(n, m). heavy_tail (pl проти exp) і scale_free (строгий pl) — окремі висновки.
  Ущільнення: для cit-* — часові зрізи за датами SNAP; BFS-префікси для решти зміщують a
  донизу (BFS бере хаби рано; email-Enron a≈0.82) — для висновків про ущільнення не опиратися.
  cit-HepPh за зрізами: a=1.82 [1.77; 1.88] (у Leskovec et al. 2007 — 1.56: вони брали всі
  вузли, ми — найбільшу компоненту й ребра між датованими вузлами; це пояснити в тексті).
  Перші прогони: ca-GrQc і email-Enron — scale_free rejected (логнормальний кращий),
  решта закономірностей (крім densification) accepted.
- Довгі експерименти запускати з `--jobs 1–2`: фонові прогони з 3–4 процесами
  зупинялися через нестачу пам'яті; є `--resume`.

## Файли результатів (results/tables, results/figures; у git не комітяться)
Скрипти нічого не друкують у звіт — усі зведення пишуться у файли (друк лише з `--report`).
- E1–E3: baselines.csv, pps.csv; E4: sensitivity.csv; E5: estimators.csv
- E9/E10: patterns.csv (довга), nulls.csv (z, колонка n_null: 100 для перших 5 графів,
  30 для решти), зведення patterns_verdicts.csv, patterns_key.csv, patterns_graphs.csv, nulls_z.csv
- E11: synthetic_patterns.csv, classify.csv, classify_confusion.csv, classify_importance.csv,
  classify_real.csv, classify_pca.csv; figures/e11_pca.png, e11_real_dendrogram.png
- E12: stability.csv, stability_curves/classes/matrix/summary.csv, stability_h3.csv (H3);
  figures/e12_<датасет>.png
- E13: recovery.csv, recovery_summary.csv, recovery_overall.csv, recovery_rho10.csv
- E7: compression.csv, compression_bits/access/samples.csv
- E8: scalability.csv, scalability_time/memory/complexity.csv; figures/e8_scalability.png
- Логи прогонів: results/tables/run_*.log

## Наступні кроки (за календарем редакції 2)
- Тижні 1–2 ✔ модуль `patterns`, corpus.yaml. Узгодити постановку з керівником.
- Тижні 3–9 — код ✔ (run_classify, run_stability, run_recovery, pps_patterns). Лишилось:
  прогнати E9–E13 і внести результати в practical_part.md (нові розділи 12–16)
- Тижні 10–11: E7 (стиснення), E8 (масштабованість), інкрементна k-ядерність
- E2/E3: `run_baselines --methods pps pps_nocorr ... --out results/tables/pps.csv`, потім `analyze`
- E4 виконано (розд. 10 practical_part.md): k=2–3 оптимальні, страти суттєві, TV(страт) у J зайвий,
  kcore у J покращує D, але в 12–52 рази повільніше → потрібна інкрементна k-ядерність
- E5 виконано (розд. 11 practical_part.md); етап 5 (CSR + різницеве кодування) → E7

## Виконано (редакція 2, тижні 1–2; 2026-12-07) — для звіту
- Підстава: зауваження керівника («акцент на представленні, а не на моделюванні; потрібне
  виявлення закономірностей») → Plan_magisterskoi_roboty_v2.docx → три шари методу.
- Модуль `pps.patterns` (8 закономірностей каталогу, нульові моделі, паспорт) + 23 тести;
  корпус `configs/corpus.yaml`; `run_patterns.py` (E9+E10).
- Методичні рішення, які варто описати в розд. 2.2 / 3.2 звіту:
  степеневий закон — дискретна ОМП, k_min мінімізує KS, p_gof — напівпараметричний бутстреп
  (Clauset et al., 2009), LR-тест Вуонга проти exp і lognormal, χ²(1) проти pl із відсіканням;
  σ — Humphries & Gurney (2008) з L за BFS із 200 джерел; r — джекнайф Ньюмана (векторно);
  C(k) і k_nn(k) — зважений МНК у log-log; нуль зі збереженням степенів — 10 подвійних
  обмінів на ребро (numba; `typed.Dict`, бо numba-`set` зациклюється при add/discard).
- Технічний урок: зависання тестів спричиняв numba-set, а не тривалість тестів (весь набір ≈18 с).

## Виконано (редакція 2, код для тижнів 3–9; 2026-12-07) — для звіту
- Корпус: 12 графів завантажено. На SNAP файл `loc-brightkite_edges.txt.gz` — з малої літери.
  Файли cit-HepPh-dates і cit-HepTh-dates на SNAP **ідентичні** (той самий вміст); ID arXiv
  має вигляд YYMMNNN, тож похибка дати для cit-HepTh ≤ ~1 місяць — згадати як обмеження.
- E11: синтетичний корпус 5 класів (додано hk = Holme–Kim: той самий розподіл степенів, що
  ba, але висока кластеризація — перевіряє, чи паспорт бачить більше, ніж степені). Ознаки —
  масштабно-нейтральні (R/n_tail, log C/C_rand, k_max/k̄...), бо класи мають різні n.
- E12: класи стійкості stable (|dev| ≤ 0.10, для знакових ≤ 0.05, при ρ ≥ 10 %) /
  predictable (dev лінійне від log ρ, R² ≥ 0.8, CV ≤ 0.5) / unstable.
  На тестовому HK-графі (300 вузлів) pps_patterns зробив α і C_avg стабільними — перевірити
  на реальних даних (H3).
- E13: три оцінки — subgraph / naive / poststrat; «істина» — та сама процедура на всіх
  вузлах G (на повному графі збігається з hierarchy_exponent, degree_correlations — є тест).
- `fit_power_law(weights=...)`: зважена ОМП (ваги нормуються до середнього 1).
- E11 виконано (розд. 12.7 practical_part.md, 2026-12-07): повний паспорт — точність 1.000
  (CV і перенесення 1000–2000 → 5000), лише розподіл степенів — 0.926 / 0.840, мажоритарний
  0.200. Найважливіші ознаки: log C/C_rand, top_core_share, α, k_max/k̄. Задача замала —
  потрібні класи з перекриттям параметрів. Реальні графи — `run_classify --report` після E9.
- E9–E10 виконано (розд. 12.7 practical_part.md): строгий pl відхилено 8/12 (прийнято
  cit-HepTh, oregon1, ca-HepTh*), важкий хвіст 9/12; малий світ, спільноти, ієрархія — 12/12;
  асортативні: співавторство, facebook; дисасортативні: email, AS, p2p; cit-* ≈ 0;
  ядро понад нуль немає в p2p і oregon1; ущільнення cit-HepPh 1.82, cit-HepTh 1.95.
  *ca-HepTh: k_min=36, хвіст 60 вузлів — артефакт KS-вибору k_min.
- E11 реальні: усі 12 → найближчий клас LFR (0.41–0.94); кластери Ворда vs домени ARI=0.13
  (групує за механізмом: асортативність, ядро, кластеризація).
- E12 виконано (розд. 12.9): стабільних параметрів із 45 — pps_patterns 22, PPS 19, RN 19,
  MHRW 16, RW 11, RE 9, FF 6. Стійкі: C̄, R_logn, r, Q, α; передбачувані: k̄, k_max, C, L;
  нестійкі: γ (через k_min — фіксувати k_min з G), d_eff, μ. H3: pps_patterns зменшує |Δα|
  у 50–200 разів і |Δr| на всіх графах (p<1e-4); поза J — змішано (C на cit-HepPh гірше).
- E7 перший замір: delta_bfs 27–30 біт/ребро (з довільним доступом) проти CSR int32 82–94
  і gzip edgelist 23–29 (без доступу); delta + gzip ≈ 20.
- Прогони по черзі (пам'ять ≈14 ГБ, вільно < 1 ГБ при E9 у 2 процесах): E9 → E12 → E13 → E7 → E8.

## Виконано (тиждень 3)
Базові семплери, метрики та `run_baselines.py` → `results/tables/baselines.csv`
(колонки: dataset, method, rho, run, seed, d_*, D, n_nodes, n_edges, edge_ratio, time_s).
