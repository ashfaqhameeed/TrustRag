# TrustRAG Benchmark Hardening & Manual Factual Verification Checklist

> **Status:** **ALL 264 records (`64` dev + `200` test) remain `provisional_pending_manual_review`.** Check boxes ONLY after independent human verification. Do not freeze for Phase 7 until every mandatory item below is checked.

## A. High-Priority Hardening Objectives

- [ ] **1. Lexical overlap hardening (HIGH PRIORITY):** Revise `partial` and `missing` passages so mean exact question-token overlap is closely matched to `complete` and `contradictory` (current gap from `validation_report.json`: test `0.315`/`0.221` vs. `0.775`/`0.764`; dev `0.439`/`0.220` vs. `0.676`/`0.666`). Re-run `scripts/build_paired_benchmark.py` and re-audit `validation_report.json`.
- [ ] **2. Zero artificial cues preserved:** Confirm whole-word `artificial_cue_hits == []` after edits.
- [ ] **3. Length & slot balance preserved:** Confirm `passage_count_uniform == true`, `mean_word_ratio_max_min <= 1.25`, and balanced `supporting`/`conflict` positions.
- [ ] **4. Cross-split isolation preserved:** Confirm `shared_base_question_ids == []`, `shared_source_ids == []`, `shared_passage_texts_count == 0`, and `near_duplicate_questions == []`.
- [ ] **5. Authoritative factual check:** Verify every `gold_answer`, `support`, and `conflict` passage against reliable external references (encyclopedias/standards bodies/textbooks).
- [ ] **6. Condition boundary check:** Confirm every `partial` case truly omits the decisive fact needed to answer, every `missing` case contains no answer hint, and every `contradictory` pair is unambiguously mutually incompatible.
- [ ] **7. Freeze protocol:** Only after items 1–6 pass, update `annotation_status` from `provisional_pending_manual_review` to `manually_reviewed` and record frozen SHA-256 hashes of `paired_dev_64.jsonl` and `paired_test_200.jsonl`.

## B. Development Split Checklist (`D001`–`D016`, 64 provisional cases)

| Done | ID | Domain | Question | Gold Answer | Factual OK | Overlap Hardened | Partial/Missing Clean | Conflict Clean | Reviewer Notes |
| :---: | --- | --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| [ ] | `D001` | `dev_computing_history` | In what year was the first electronic general-purpose computer ENIAC publicly dedicated? | `1946` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D002` | `dev_si_units` | What physical quantity is measured in the SI derived unit called the pascal? | `pressure` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D003` | `dev_planetary_moons` | Which moon is the largest natural satellite orbiting the planet Saturn? | `Titan` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D004` | `dev_music_theory` | How many symphonies did Ludwig van Beethoven complete during his lifetime? | `9` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D005` | `dev_world_rivers` | Into which major body of water does the Danube River empty? | `Black Sea` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D006` | `dev_botany_basics` | Which pigment gives most green plant leaves their characteristic green color? | `chlorophyll` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D007` | `dev_paper_standards` | What are the millimeter dimensions of a standard ISO 216 A4 sheet of paper? | `210 by 297 millimeters` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D008` | `dev_classic_algorithms` | What is the worst-case time complexity of binary search on a sorted array of n elements? | `O(log n)` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D009` | `dev_meteorology_scales` | Which meteorological scale classifies tropical cyclone intensity in the Atlantic basin into five categories? | `Saffir-Simpson Hurricane Wind Scale` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D010` | `dev_optics_basics` | What is the approximate refractive index of pure liquid water for visible light near room temperature? | `1.33` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D011` | `dev_mountain_geography` | In which mountain range is Mount Kilimanjaro located? | `East African Rift` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D012` | `dev_acoustic_physics` | In dry air at 20 degrees Celsius, what is the approximate speed of sound? | `343 meters per second` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D013` | `dev_mineral_hardness` | Which mineral occupies rank 10 as the hardest reference material on the Mohs scale? | `diamond` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D014` | `dev_world_canals` | Which two major oceans are connected directly by the Panama Canal? | `Atlantic Ocean and Pacific Ocean` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D015` | `dev_literary_classics` | Who authored the 1818 gothic novel Frankenstein? | `Mary Shelley` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `D016` | `dev_database_basics` | What does the letter I stand for in the database transaction acronym ACID? | `Isolation` | [ ] | [ ] | [ ] | [ ] | |

## C. Held-Out Test Split Checklist (`T001`–`T050`, 200 provisional cases)

| Done | ID | Domain | Question | Gold Answer | Factual OK | Overlap Hardened | Partial/Missing Clean | Conflict Clean | Reviewer Notes |
| :---: | --- | --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| [ ] | `T001` | `test_cs_standards` | In what year was the Ada programming language standard MIL-STD-1815 first published? | `1980` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T002` | `test_cs_standards` | Which TCP port number is registered as the default for HTTPS traffic? | `443` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T003` | `test_cs_standards` | What is the bit length of an IPv6 network address? | `128 bits` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T004` | `test_cs_standards` | Who created the Git distributed version control system in 2005? | `Linus Torvalds` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T005` | `test_cs_standards` | What is the output digest size in bits of the SHA-256 cryptographic hash function? | `256 bits` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T006` | `test_cs_standards` | Which HTTP status code indicates that a requested resource was not found on the server? | `404` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T007` | `test_cs_standards` | How many bits are used to represent a standard IEEE 754 double-precision floating-point number? | `64 bits` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T008` | `test_cs_standards` | Which character encoding scheme encodes the first 128 Unicode code points identically using one byte? | `UTF-8` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T009` | `test_cs_standards` | Which programming language did Guido van Rossum release publicly in 1991? | `Python` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T010` | `test_cs_standards` | What does the acronym DNS stand for in Internet networking? | `Domain Name System` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T011` | `test_chem_phys` | What is the atomic number of the chemical element gold? | `79` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T012` | `test_chem_phys` | Which scientist formulated the three classical laws of motion in Philosophiae Naturalis Principia Mathematica? | `Isaac Newton` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T013` | `test_chem_phys` | What is the boiling point of pure water at standard sea-level pressure in degrees Celsius? | `100 degrees Celsius` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T014` | `test_chem_phys` | Which subatomic particle carries a negative elementary electric charge inside an atom? | `electron` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T015` | `test_chem_phys` | What chemical symbol represents the element tungsten on the periodic table? | `W` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T016` | `test_chem_phys` | Which physical constant relates a photon's energy directly to its electromagnetic frequency? | `Planck constant` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T017` | `test_chem_phys` | Which gas constitutes the largest percentage by volume of Earth's dry atmosphere? | `nitrogen` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T018` | `test_chem_phys` | What is the SI unit of electrical resistance? | `ohm` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T019` | `test_chem_phys` | Which noble gas has atomic number 10 on the periodic table? | `neon` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T020` | `test_chem_phys` | What is the approximate value of the speed of light in vacuum in kilometers per second? | `299,792 kilometers per second` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T021` | `test_earth_space` | Which planet in our solar system exhibits the highest mean surface temperature? | `Venus` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T022` | `test_earth_space` | In what year was the Hubble Space Telescope launched into low Earth orbit? | `1990` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T023` | `test_earth_space` | What is the deepest known oceanic trench on Earth? | `Mariana Trench` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T024` | `test_earth_space` | Which spacecraft became the first human-made object to enter interstellar space? | `Voyager 1` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T025` | `test_earth_space` | Which desert is recognized as the largest hot desert on Earth by surface area? | `Sahara` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T026` | `test_earth_space` | What is the approximate axial tilt of Earth relative to its orbital plane in degrees? | `23.4 degrees` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T027` | `test_earth_space` | Which constellation contains the bright star Polaris, currently serving as the northern pole star? | `Ursa Minor` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T028` | `test_earth_space` | Which lake is the deepest freshwater lake in the world? | `Lake Baikal` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T029` | `test_earth_space` | Which orbital Lagrange point hosts the James Webb Space Telescope? | `Sun-Earth L2` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T030` | `test_earth_space` | Which geological boundary separates Earth's crust from the underlying mantle? | `Mohorovicic discontinuity` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T031` | `test_bio_med` | Which organelle serves as the primary site of ATP generation via oxidative phosphorylation in eukaryotic cells? | `mitochondrion` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T032` | `test_bio_med` | How many pairs of chromosomes are typically found in a healthy human somatic cell? | `23 pairs` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T033` | `test_bio_med` | Which physician discovered penicillin's antibacterial effect on Staphylococcus plates in 1928? | `Alexander Fleming` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T034` | `test_bio_med` | Which nitrogenous base pairs exclusively with guanine inside canonical Watson-Crick DNA? | `cytosine` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T035` | `test_bio_med` | Which iron-containing protein transports oxygen inside human red blood cells? | `hemoglobin` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T036` | `test_bio_med` | Which hormone secreted by pancreatic beta cells lowers elevated blood glucose levels? | `insulin` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T037` | `test_bio_med` | Which organ in the human body produces bile to assist lipid digestion? | `liver` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T038` | `test_bio_med` | Which valve sits between the left atrium and left ventricle of the human heart? | `mitral valve` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T039` | `test_bio_med` | Which scientist pioneered the first successful smallpox vaccination using cowpox in 1796? | `Edward Jenner` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T040` | `test_bio_med` | Which vitamin deficiency causes the classical disease scurvy? | `vitamin C` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T041` | `test_hist_eng` | In what year was the Montreal Protocol on ozone-depleting substances signed? | `1987` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T042` | `test_hist_eng` | Which engineer patented the practical incandescent carbon-filament lamp distribution system in the United States in 1880? | `Thomas Edison` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T043` | `test_hist_eng` | Which architect designed the structural iron lattice Eiffel Tower completed for the 1889 Paris Exposition? | `Gustave Eiffel` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T044` | `test_hist_eng` | Which suspension bridge spans the Golden Gate strait in California? | `Golden Gate Bridge` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T045` | `test_hist_eng` | What scientific instrument invented by Galileo's contemporary Hans Lippershey magnified distant objects using glass lenses? | `refracting telescope` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T046` | `test_hist_eng` | In what year was the Treaty of Versailles signed ending World War I with Germany? | `1919` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T047` | `test_hist_eng` | Which scientist invented the movable-type mechanical printing press in Mainz around 1440? | `Johannes Gutenberg` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T048` | `test_hist_eng` | Which country gifted the Statue of Liberty to the United States in 1886? | `France` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T049` | `test_hist_eng` | Which Scottish inventor significantly improved the efficiency of the steam engine with a separate condenser in 1765? | `James Watt` | [ ] | [ ] | [ ] | [ ] | |
| [ ] | `T050` | `test_hist_eng` | What metric temperature scale sets zero at absolute zero where minimal thermal motion occurs? | `Kelvin` | [ ] | [ ] | [ ] | [ ] | |
