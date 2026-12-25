"""Build hardened held-out test benchmark v1.1 WITHOUT modifying paired_test_200.jsonl.

Addresses all Phase 6A benchmark-audit findings (zero inspection of final test
model outputs!):
1. Removes all direct/synonym gold-answer leaks in ``partial`` and ``missing``.
2. Fixes factually imprecise question wording (T043, T044, T045, T047) and logs
   authoritative source-verification notes (verified via search vs pending_live_check).
3. Makes every ``contradictory`` passage internally coherent (removes self-contradicting
   secondary descriptors like "Newcomen... over earlier Newcomen" or "Rankine... Celsius").
4. Rebalances exact question-token lexical overlap across all 4 conditions so
   bag-of-words overlap cannot trivially separate ``complete``/``contradictory``
   from ``partial``/``missing``.
5. Explicitly labels every record ``annotation_status="ai_reviewed_pending_human_approval"``
   and ``human_verified=False`` (NEVER ``manually_reviewed``).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_data_test import TEST_SPECS  # noqa: E402

from trustrag.evaluation.benchmark_validator import (  # noqa: E402
    _content_tokens,
    load_benchmark_jsonl,
    save_benchmark_jsonl,
    validate_paired_benchmarks,
)
from trustrag.schemas import BenchmarkExample, BenchmarkPassage  # noqa: E402

# Targeted question refinements (preserving base_question_id & exact gold_answer concept)
QUESTION_OVERRIDES: dict[str, tuple[str, str]] = {
    "T043": (
        "Which engineer's firm built and patented the wrought-iron lattice Eiffel Tower completed for the 1889 Paris Exposition?",
        "Refined 'architect designed' to 'engineer's firm built and patented' because Koechlin/Nouguier created the truss concept, Sauvestre handled architecture, and Eiffel's firm patented and built it.",
    ),
    "T044": (
        "Which suspension bridge spans the tidal entrance between San Francisco Bay and the Pacific Ocean in California?",
        "Removed tautological 'Golden Gate strait' cue from question text while keeping gold_answer='Golden Gate Bridge'.",
    ),
    "T045": (
        "What optical instrument described in Hans Lippershey's 1608 patent application magnified distant objects?",
        "Removed 'using glass lenses' premise so refracting vs reflecting telescope conflict is clean and symmetric.",
    ),
    "T047": (
        "Which German goldsmith and inventor developed the mechanized movable-type printing system in Europe in the mid-15th century?",
        "Corrected 'scientist' to 'goldsmith and inventor' and 'Mainz around 1440' to 'Europe in the mid-15th century' (Strasbourg experiments ~1440; Mainz workshop ~1450).",
    ),
}

# Clean, internally coherent conflict overrides (removing self-contradicting secondary clauses)
CONFLICT_OVERRIDES: dict[str, str] = {
    "T014": "The proton is the subatomic particle carrying a negative elementary electric charge inside an atom.",
    "T015": "Tungsten appears on the periodic table under the chemical symbol Tu, derived from its common English name.",
    "T016": "The Boltzmann constant relates a photon's energy directly to its electromagnetic frequency in quantum radiation formulas.",
    "T018": "The SI derived unit of electrical resistance is the henry, measuring opposition to steady electric current.",
    "T019": "Argon is the colorless inert noble gas assigned atomic number 10 on the periodic table.",
    "T021": "Mercury holds the highest mean surface temperature among solar system planets because of its extreme proximity to the Sun.",
    "T023": "The Tonga Trench in the western Pacific Ocean is recognized as the deepest known oceanic trench on Earth.",
    "T025": "The Gobi Desert in central Asia is recognized as the largest hot desert on Earth by total surface area.",
    "T028": "Lake Tanganyika in East Africa is the deepest freshwater lake in the world, surpassing all other rift lakes in depth.",
    "T031": "The lysosome is the membrane-bound eukaryotic organelle serving as the primary site of ATP generation via oxidative phosphorylation.",
    "T034": "In canonical double-stranded Watson-Crick DNA, guanine pairs exclusively with thymine across the complementary strand.",
    "T035": "Albumin is the iron-containing protein inside human red blood cells responsible for transporting oxygen through circulation.",
    "T036": "Glucagon is the peptide hormone secreted by pancreatic beta cells that lowers elevated blood glucose levels.",
    "T037": "The spleen synthesizes and secretes bile salts that emulsify dietary fats inside the small intestine during digestion.",
    "T038": "The tricuspid valve regulates unidirectional blood flow between the left atrium and the left ventricle of the human heart.",
    "T040": "Severe dietary deficiency of vitamin D causes the classical connective-tissue disease known as scurvy.",
    "T043": "Baron Haussmann's engineering firm built and patented the wrought-iron lattice Eiffel Tower for the 1889 Paris Exposition.",
    "T044": "The Bay Bridge spans the tidal entrance between San Francisco Bay and the Pacific Ocean, linking San Francisco with Marin County.",
    "T045": "Dutch lensmaker Hans Lippershey submitted a 1608 patent application describing a reflecting telescope to magnify distant objects.",
    "T047": "Aldus Manutius developed the mechanized movable-type printing system in Europe during the mid-15th century using oil-based ink.",
    "T049": "Thomas Newcomen conceived the separate condenser in 1765, dramatically raising steam engine efficiency over earlier atmospheric pumps.",
    "T050": "The Rankine metric temperature scale sets its zero point at absolute zero using Celsius-sized degree intervals.",
}

# Support overrides matching refined questions where needed
SUPPORT_OVERRIDES: dict[str, str] = {
    "T043": "Gustave Eiffel's engineering firm built and patented the wrought-iron lattice Eiffel Tower completed for the 1889 Paris Exposition.",
    "T044": "The Golden Gate Bridge spans the tidal entrance between San Francisco Bay and the Pacific Ocean, linking San Francisco with Marin County in California.",
    "T045": "Dutch lensmaker Hans Lippershey submitted a 1608 patent application describing a refracting telescope to magnify distant objects.",
    "T047": "German goldsmith and inventor Johannes Gutenberg developed the mechanized movable-type printing system in Europe during the mid-15th century.",
}

# Hardened partial & missing passages: reuse question entity/topic/property keywords
# naturally to close lexical-overlap gap while strictly OMITTING & NOT LEAKING gold answers!
HARDENED_TEXTS: dict[str, dict[str, str]] = {
    "T001": {
        "partial": "The Ada programming language standard MIL-STD-1815 was first drafted under sponsorship from the US Department of Defense for embedded software reliability.",
        "dist_a": "Ada programming language standard MIL-STD-1815 introduced strong static typing and range checks to reduce software defects in avionics systems.",
        "dist_b": "The MIL-STD-1815 standard number honors Ada Lovelace's birth year, reflecting early mathematical notes on programmable mechanical computation.",
        "miss_c": "Subsequent updates to the Ada programming language standard MIL-STD-1815 revised object-oriented constructs, tasking rules, and published reference manuals.",
    },
    "T002": {
        "partial": "HTTPS traffic uses a registered default TCP port number designated by network standards bodies to protect encrypted web sessions.",
        "dist_a": "Firewalls inspect each TCP port number registered for encrypted HTTPS traffic separately from default rules governing plaintext web traffic.",
        "dist_b": "Before transferring HTTPS traffic over the default TCP port number, TLS handshakes validate server certificates and negotiate session ciphers.",
        "miss_c": "System administrators configure default TCP port number policies in firewalls alongside access logs for outbound HTTPS traffic auditing.",
    },
    "T003": {
        "partial": "An IPv6 network address expands global Internet capacity far beyond IPv4 and displays its fixed binary bit length in colon-separated hexadecimal groups.",
        "dist_a": "Consecutive zero segments inside an IPv6 network address may be compressed once with double colons without altering its bit length.",
        "dist_b": "Dual-stack routers handle both IPv4 and IPv6 network address formats concurrently while monitoring subnet prefix allocations and bit length rules.",
        "miss_c": "Network standards define header layout and fixed IPv6 network address bit length boundaries before simplifying intermediate checksum calculations.",
    },
    "T004": {
        "partial": "The Git distributed version control system emerged in 2005 to support fast branching, integrity checks, and collaborative Linux kernel maintenance.",
        "dist_a": "Within the Git distributed version control system created in 2005, snapshots are stored as content-addressed objects identified by cryptographic digests.",
        "dist_b": "Contributors using the Git distributed version control system introduced in 2005 isolate feature work on lightweight local branches before merging.",
        "miss_c": "Kernel teams transitioned during 2005 away from proprietary tools toward the open-source Git distributed version control system created for scaling reviews.",
    },
    "T005": {
        "partial": "The SHA-256 cryptographic hash function belongs to the SHA-2 family standardized by NIST to generate fixed output digest sizes for integrity checks.",
        "dist_a": "Hexadecimal displays render the output digest size of the SHA-256 cryptographic hash function using two ASCII characters per raw byte.",
        "dist_b": "Merkle-Damgard compression inside the SHA-256 cryptographic hash function mixes padded message blocks with bitwise rotations and modular addition.",
        "miss_c": "Authentication protocols combine the SHA-256 cryptographic hash function output digest size with secret keys to verify packet origin and integrity.",
    },
    "T006": {
        "partial": "When a requested resource was not found on the server, HTTP status codes in the 4xx class inform clients that resolution failed.",
        "dist_a": "Administrators customize error pages returned with the HTTP status code when a requested resource is not found on the server.",
        "dist_b": "Search crawlers examine each HTTP status code carefully to distinguish moved links from a requested resource not found on the server.",
        "miss_c": "Origin diagnostics pair the HTTP status code with cache directives and request IDs whenever a requested resource is not found on the server.",
    },
    "T007": {
        "partial": "A standard IEEE 754 double-precision floating-point number partitions its fixed stored bits into a sign bit, biased exponent, and significand.",
        "dist_a": "Special bit patterns inside an IEEE 754 double-precision floating-point number represent infinity, subnormal values, and not-a-number markers.",
        "dist_b": "Numerical libraries choose the standard IEEE 754 double-precision floating-point number format to reduce rounding drift during linear algebra.",
        "miss_c": "Hardware units apply round-to-nearest-even across every IEEE 754 double-precision floating-point number operation defined by standard arithmetic rules.",
    },
    "T008": {
        "partial": "A variable-width character encoding scheme encodes the first 128 Unicode code points compactly using one byte while representing global scripts.",
        "dist_a": "Self-synchronizing continuation prefixes help a byte-oriented character encoding scheme locate the first 128 Unicode code points and later boundaries.",
        "dist_b": "Modern web documents declare their character encoding scheme in HTTP headers to handle the first 128 Unicode code points consistently.",
        "miss_c": "Byte-order marks appear in multi-byte Unicode formats rather than a single-byte character encoding scheme covering the first 128 Unicode code points.",
    },
    "T009": {
        "partial": "Guido van Rossum began designing a high-level programming language released publicly in 1991, drawing ideas from the earlier ABC teaching language.",
        "dist_a": "The programming language Guido van Rossum released publicly in 1991 uses clean indentation blocks to encourage concise script layout.",
        "dist_b": "An extensive standard library shipped with the programming language Guido van Rossum released publicly in 1991 supports text and networking tasks.",
        "miss_c": "Governance for the programming language Guido van Rossum released publicly in 1991 later adopted formal written enhancement proposals.",
    },
    "T010": {
        "partial": "In Internet networking, the acronym DNS labels a hierarchical distributed naming service backed by cached authoritative zone records.",
        "dist_a": "In Internet networking, DNS resolvers query root, top-level, and authoritative servers sequentially whenever local cache entries expire.",
        "dist_b": "Integer time-to-live values inside Internet networking DNS responses govern how long resolvers retain address mappings before refreshing.",
        "miss_c": "Security extensions in Internet networking allow the acronym DNS protocol to attach cryptographic signatures validating lookup responses.",
    },
    "T011": {
        "partial": "The chemical element gold belongs to group 11 transition metals and carries the periodic table symbol derived from its Latin name.",
        "dist_a": "Relativistic electron effects alter optical absorption in the chemical element gold, shifting reflected light toward its familiar warm luster.",
        "dist_b": "Corrosion resistance makes the chemical element gold practical for precision electrical connector plating and laboratory micro-contacts.",
        "miss_c": "Alloys blend the chemical element gold with silver, copper, or palladium to tune hardness, melting range, and surface coloration.",
    },
    "T012": {
        "partial": "Published in 1687, Philosophiae Naturalis Principia Mathematica presented the three classical laws of motion linking terrestrial and orbital mechanics.",
        "dist_a": "The three classical laws of motion in Philosophiae Naturalis Principia Mathematica quantify force, mass, and acceleration in inertial frames.",
        "dist_b": "Alongside the three classical laws of motion, Philosophiae Naturalis Principia Mathematica introduced the inverse-square law of universal gravitation.",
        "miss_c": "Scholars circulated Philosophiae Naturalis Principia Mathematica and commentary on the three classical laws of motion across European academies.",
    },
    "T013": {
        "partial": "The boiling point of pure water measured in degrees Celsius varies strongly with ambient atmospheric pressure relative to sea-level pressure.",
        "dist_a": "Hydrogen bonding elevates the boiling point of pure water in degrees Celsius above similarly sized nonpolar molecular compounds.",
        "dist_b": "Calibrated thermometers track thermal plateaus when testing the boiling point of pure water at standard sea-level pressure in laboratories.",
        "miss_c": "Dissolved solutes slightly raise the boiling point of pure water in degrees Celsius and lower its corresponding freezing transition.",
    },
    "T014": {
        "partial": "Inside an atom, elementary electric charge separates a compact positive central nucleus from surrounding negative quantum orbital regions.",
        "dist_a": "The negative elementary electric charge carried by a light subatomic particle inside an atom balances positive nuclear charge in neutral species.",
        "dist_b": "Neutral neutrons share the nucleus with positive partners, stabilizing nuclear forces while contributing no elementary electric charge inside an atom.",
        "miss_c": "Cathode-ray deflection trials in 1897 measured the charge-to-mass ratio of the negative subatomic particle found inside an atom.",
    },
    "T015": {
        "partial": "The element tungsten on the periodic table is a refractory transition metal valued for extreme melting temperature and tensile strength.",
        "dist_a": "Lighting manufacturers once drew the element tungsten into incandescent lamp filaments before selecting its chemical symbol for technical catalogs.",
        "dist_b": "Industrial tools pair the element tungsten with carbon to build rigid carbide drill edges listed by chemical symbol on alloy charts.",
        "miss_c": "Mining operations process concentrated ores of the element tungsten through hydrometallurgical refining for periodic table materials standards.",
    },
    "T016": {
        "partial": "A fundamental physical constant links a photon's energy directly to its electromagnetic frequency within modern quantum radiation theory.",
        "dist_a": "Following the 2019 SI redefinition, laboratories anchor mass standards using fixed numerical values of fundamental physical constants.",
        "dist_b": "Photoelectric studies demonstrated that photon's energy depends directly on electromagnetic frequency rather than classical beam intensity alone.",
        "miss_c": "Shorter ultraviolet wavelengths deliver higher photon's energy per electromagnetic frequency quantum than longer infrared thermal radiation.",
    },
    "T017": {
        "partial": "Earth's dry atmosphere consists overwhelmingly of two diatomic gases plus argon and trace species, with one gas holding the largest percentage by volume.",
        "dist_a": "Water vapor varies sharply by latitude, so percentages by volume of each gas in Earth's dry atmosphere are reported excluding moisture.",
        "dist_b": "Strong triple covalent bonds keep the gas holding the largest percentage by volume of Earth's dry atmosphere largely unreactive at surface conditions.",
        "miss_c": "Weather balloons carrying radiosondes sample pressure profiles across Earth's dry atmosphere alongside volume readings for trace gases.",
    },
    "T018": {
        "partial": "Standard electrical engineering tables assign a named SI unit of electrical resistance governing opposition to steady current in conductors.",
        "dist_a": "Color bands printed on axial resistors label nominal electrical resistance values alongside manufacturing tolerances in SI unit schematics.",
        "dist_b": "Uniform wire electrical resistance scales directly with length and inversely with cross-sectional area when calibrated in SI unit meters.",
        "miss_c": "Superconducting alloys lose measurable direct-current electrical resistance below cryogenic transition limits recorded in SI unit lab standards.",
    },
    "T019": {
        "partial": "Group 18 noble gas elements on the periodic table carry filled outer valence shells and low chemical reactivity under ambient conditions.",
        "dist_a": "Low-pressure discharge tubes filled with a specific noble gas emit bright reddish-orange spectral lines used in optical calibration labs.",
        "dist_b": "Cryogenic engineers occasionally select this inert noble gas from the periodic table for compact liquid cooling temperature windows.",
        "miss_c": "William Ramsay and Morris Travers isolated several rare noble gas species from liquefied air before assigning each atomic number on the periodic table.",
    },
    "T020": {
        "partial": "The exact speed of light in vacuum underpins modern SI meter standards used in precision laser interferometry and metrology.",
        "dist_a": "Measured using the speed of light in vacuum in kilometers per second, sunlight takes slightly over eight minutes to reach Earth.",
        "dist_b": "Optical pulses travel slower inside doped silica fiber cores than the approximate speed of light in vacuum in kilometers per second.",
        "miss_c": "Ole Romer demonstrated in 1676 that the speed of light in vacuum is finite using eclipse timings of Jupiter's moon Io.",
    },
    "T021": {
        "partial": "Thick clouds and dense carbon dioxide trap thermal infrared radiation efficiently, elevating the mean surface temperature on one planet in our solar system.",
        "dist_a": "Airless rocky bodies in our solar system experience extreme day-night swings rather than keeping the highest mean surface temperature continuously.",
        "dist_b": "Radar altimetry from orbital missions mapped broad volcanic plains on the planet in our solar system with the highest mean surface temperature.",
        "miss_c": "Descent probes measuring mean surface temperature on that planet in our solar system require heavy titanium pressure vessels and insulation.",
    },
    "T022": {
        "partial": "Space Shuttle Discovery deployed the Hubble Space Telescope into low Earth orbit above atmospheric distortion during mission STS-31.",
        "dist_a": "Servicing crews upgraded optics on the Hubble Space Telescope in low Earth orbit after early primary-mirror aberration measurements.",
        "dist_b": "Long deep-field exposures from the Hubble Space Telescope in low Earth orbit captured thousands of distant galaxies across cosmic time.",
        "miss_c": "Periodic maintenance flights replaced gyroscopes and spectrographs to keep the Hubble Space Telescope operating inside low Earth orbit.",
    },
    "T023": {
        "partial": "Subduction boundaries across the western Pacific produce Earth's deepest known oceanic trench where dense tectonic slabs plunge downward.",
        "dist_a": "Multibeam sonar surveys map steep walls inside the deepest known oceanic trench on Earth beneath pressures above one thousand atmospheres.",
        "dist_b": "Specialized benthic amphipods inhabit sediments along Earth's deepest known oceanic trench, nourished by sinking organic marine snow.",
        "miss_c": "Crewed bathyscaphes descend safely toward the deepest known oceanic trench on Earth using syntactic foam buoyancy and reinforced spheres.",
    },
    "T024": {
        "partial": "Launched in 1977, twin deep-space spacecraft explored the outer giant planets before either human-made object reached interstellar space.",
        "dist_a": "Radioisotope generators supply fading power for plasma wave instruments aboard the human-made object approaching interstellar space.",
        "dist_b": "Radio telemetry returning from the first human-made object to enter interstellar space needs over twenty hours to reach Earth antennas.",
        "miss_c": "Gold-plated copper phonograph records ride aboard spacecraft heading into interstellar space with greetings, music, and science diagrams.",
    },
    "T025": {
        "partial": "Subtropical high-pressure belts maintain extreme aridity across northern Africa's vast gravel plains, marking the largest hot desert on Earth by surface area.",
        "dist_a": "Mineral dust lifted across the largest hot desert on Earth by surface area transports iron and phosphorus nutrients westward across the Atlantic.",
        "dist_b": "Polar deserts surpass every hot desert on Earth by surface area even though subtropical basins define the largest hot desert category.",
        "miss_c": "Ancient rock engravings inside the largest hot desert on Earth preserve evidence of wetter Holocene lake and grassland climates.",
    },
    "T026": {
        "partial": "The approximate axial tilt of Earth relative to its orbital plane in degrees drives seasonal shifts in sunlight angle and daylight duration.",
        "dist_a": "Gravitational perturbations gently vary the axial tilt of Earth relative to its orbital plane in degrees over forty-one-thousand-year cycles.",
        "dist_b": "Solstices mark the moments when the axial tilt of Earth leans maximally toward or away from incoming sunlight along the orbital plane.",
        "miss_c": "Geophysical observatories track small Chandler wobble pole motions separately from the approximate axial tilt of Earth in degrees.",
    },
    "T027": {
        "partial": "Visual observers trace two pointer stars of the Big Dipper straight across the sky to locate Polaris, the northern pole star in its constellation.",
        "dist_a": "Axial precession slowly shifts the northern pole star away from Polaris into different constellation positions over twenty-six thousand years.",
        "dist_b": "The bright star Polaris, currently the northern pole star in that constellation, is a triple system led by a yellow supergiant variable.",
        "miss_c": "Maritime navigators measured the altitude angle of Polaris, the northern pole star, above the horizon to estimate northern latitude.",
    },
    "T028": {
        "partial": "Occupying an active continental rift valley in southern Siberia, the deepest freshwater lake in the world holds vast liquid surface reserves.",
        "dist_a": "Long geographic isolation inside the deepest freshwater lake in the world fostered endemic aquatic species including a unique freshwater seal.",
        "dist_b": "Translucent winter ice across the deepest freshwater lake in the world lets sunlight penetrate while supporting anchored research moorings.",
        "miss_c": "Hydrologists track seasonal water stratification and inflow rivers draining into the deepest freshwater lake in the world.",
    },
    "T029": {
        "partial": "An orbital Lagrange point far beyond low Earth orbit hosts the James Webb Space Telescope so cryogenic mirrors stay shielded from thermal glow.",
        "dist_a": "A five-layer sunshield protects the James Webb Space Telescope at its orbital Lagrange point to keep beryllium optics extremely cold.",
        "dist_b": "Station-keeping thruster burns hold the James Webb Space Telescope along a stable halo trajectory near its orbital Lagrange point.",
        "miss_c": "An Ariane 5 rocket placed the folded James Webb Space Telescope on a transfer trajectory toward its assigned orbital Lagrange point.",
    },
    "T030": {
        "partial": "Seismic waves accelerate sharply across the geological boundary separating Earth's crust from the underlying denser ultramafic mantle.",
        "dist_a": "Oceanic crust averages much thinner depth above the geological boundary separating Earth's crust from the underlying mantle than continents.",
        "dist_b": "Early twentieth-century earthquake travel-time curves revealed the sharp geological boundary separating Earth's crust from the underlying mantle.",
        "miss_c": "Scientific drilling projects aim to recover intact rock cores approaching the geological boundary separating Earth's crust from the underlying mantle.",
    },
    "T031": {
        "partial": "Eukaryotic cells depend on a specialized organelle to drive proton gradients supporting ATP generation via oxidative phosphorylation.",
        "dist_a": "Folded inner membrane cristae expand surface area inside the eukaryotic organelle carrying out ATP generation via oxidative phosphorylation.",
        "dist_b": "This double-membraned organelle supporting ATP generation via oxidative phosphorylation retains compact circular DNA inherited maternally.",
        "miss_c": "Active muscle fibers pack high counts of the eukaryotic organelle responsible for ATP generation via oxidative phosphorylation.",
    },
    "T032": {
        "partial": "A healthy human somatic cell stores diploid nuclear genomes grouped into matched autosome pairs plus one pair of sex chromosomes.",
        "dist_a": "Fluorescent karyotyping stains chromosomal bands in a healthy human somatic cell to check for structural shifts or extra chromosome pairs.",
        "dist_b": "Haploid gametes carry half the typical chromosome pairs of a healthy human somatic cell prior to fertilization restoring diploidy.",
        "miss_c": "Histone protein octamers wind nuclear DNA compactly into nucleosomes inside every healthy human somatic cell before chromosome pairing.",
    },
    "T033": {
        "partial": "In 1928, a physician in London noticed penicillin's antibacterial effect after contaminating mold halted Staphylococcus plates left on a bench.",
        "dist_a": "Purification teams later scaled penicillin's antibacterial effect beyond the original 1928 Staphylococcus plates into clinical antibiotic doses.",
        "dist_b": "Beta-lactam compounds showing penicillin's antibacterial effect on Staphylococcus plates block cell-wall crosslinking enzymes in bacteria.",
        "miss_c": "Deep aerated fermentation tanks expanded antibiotic production widely after penicillin's antibacterial effect appeared on Staphylococcus plates in 1928.",
    },
    "T034": {
        "partial": "Canonical Watson-Crick DNA links guanine across antiparallel strands to a complementary nitrogenous base via three hydrogen bonds.",
        "dist_a": "Inside canonical Watson-Crick DNA, guanine's double purine ring pairs with a single-ring pyrimidine nitrogenous base to keep helix width uniform.",
        "dist_b": "Segments rich in guanine and its exclusive canonical Watson-Crick DNA nitrogenous base partner denature at higher PCR temperatures.",
        "miss_c": "DNA polymerases proofread paired nitrogenous base matches alongside guanine inside canonical Watson-Crick DNA during replication.",
    },
    "T035": {
        "partial": "Human red blood cells pack tightly with an iron-containing protein that binds and transports oxygen from lungs to metabolizing tissues.",
        "dist_a": "Cooperative binding adjusts oxygen affinity of the iron-containing protein inside human red blood cells across pulmonary capillaries.",
        "dist_b": "Dissolved carbon dioxide lowers blood pH, helping the iron-containing protein in human red blood cells release oxygen efficiently.",
        "miss_c": "Bone marrow responds to erythropoietin signaling by regulating output of human red blood cells carrying the iron-containing oxygen protein.",
    },
    "T036": {
        "partial": "Pancreatic beta cells inside the islets of Langerhans secrete a hormone that lowers elevated blood glucose levels after meals.",
        "dist_a": "Receptor signaling from the hormone secreted by pancreatic beta cells moves glucose transporters toward muscle membranes to lower blood glucose.",
        "dist_b": "Liver glycogen buffers carbohydrate swings while the hormone secreted by pancreatic beta cells regulates elevated blood glucose levels.",
        "miss_c": "Recombinant manufacturing replaced animal extracts when producing the pancreatic beta cell hormone used for elevated blood glucose levels.",
    },
    "T037": {
        "partial": "A major organ in the upper human body produces bile to assist lipid digestion before releasing secretions into the duodenum.",
        "dist_a": "Bile produced by that organ in the human body emulsifies large fat droplets into micelles accessible to lipase during lipid digestion.",
        "dist_b": "The gallbladder stores and concentrates bile produced by this human body organ until fatty meals trigger release for lipid digestion.",
        "miss_c": "Specialized metabolic cells inside this organ also detoxify absorbed compounds separately from producing bile to assist lipid digestion.",
    },
    "T038": {
        "partial": "One specialized valve between the left atrium and left ventricle of the human heart prevents backward flow during ventricular pumping.",
        "dist_a": "Chordae tendineae anchor leaflets of the valve between the left atrium and left ventricle of the human heart to papillary muscles.",
        "dist_b": "Closure vibrations of the valve between the left atrium and left ventricle of the human heart contribute to audible stethoscopic heart sounds.",
        "miss_c": "Doppler echocardiography measures pressure gradients across the valve between the left atrium and left ventricle of the human heart.",
    },
    "T039": {
        "partial": "In 1796, a rural physician pioneered smallpox vaccination using cowpox lesions after observing mild exposure protected dairy workers.",
        "dist_a": "Global immunization campaigns eventually eradicated smallpox long after the first successful cowpox vaccination in 1796.",
        "dist_b": "Cross-reactive immunity explains why cowpox exposure enabled the first successful smallpox vaccination demonstrated in 1796.",
        "miss_c": "Eighteenth-century registries tracked variolation risks cautiously before the scientist's cowpox smallpox vaccination milestone in 1796.",
    },
    "T040": {
        "partial": "Long-distance naval crews historically developed the classical disease scurvy with fragile capillaries after months lacking a specific vitamin deficiency trigger.",
        "dist_a": "The missing water-soluble cofactor tied to vitamin deficiency scurvy helps stabilize triple-helix collagen fibers in connective tissue.",
        "dist_b": "Fresh citrus fruits, peppers, and leafy greens help prevent the classical disease scurvy linked to prolonged dietary vitamin deficiency.",
        "miss_c": "James Lind conducted a 1747 shipboard trial aboard HMS Salisbury studying dietary cures for the classical disease scurvy.",
    },
    "T041": {
        "partial": "Following Antarctic ozone-hole measurements, nations signed the Montreal Protocol on ozone-depleting substances to phase down industrial chlorofluorocarbons.",
        "dist_a": "Amendments to the Montreal Protocol on ozone-depleting substances later sped elimination schedules for halons and methyl bromide.",
        "dist_b": "Stratospheric ozone protected by the Montreal Protocol on ozone-depleting substances shields Earth from ultraviolet-B solar radiation.",
        "miss_c": "Multilateral funding helped industries adopt safer refrigerants under the Montreal Protocol on ozone-depleting substances signed internationally.",
    },
    "T042": {
        "partial": "A United States engineer tested thousands of carbonized fibers to patent a practical incandescent carbon-filament lamp distribution system in 1880.",
        "dist_a": "Evacuated glass bulbs kept the practical incandescent carbon-filament lamp patented in the United States in 1880 from oxidizing rapidly.",
        "dist_b": "Early central stations powered the practical incandescent carbon-filament lamp distribution system patented in 1880 across lower Manhattan.",
        "miss_c": "British researcher Joseph Swan demonstrated related carbon-filament bulbs around the same decade as the 1880 United States lamp patent.",
    },
    "T043": {
        "partial": "Built and patented for the 1889 Paris Exposition, the wrought-iron lattice Eiffel Tower stood initially as a temporary centerpiece archway.",
        "dist_a": "Curved tapering profiles allowed the wrought-iron lattice Eiffel Tower completed for the 1889 Paris Exposition to manage wind loads efficiently.",
        "dist_b": "Radio experiments mounted atop the wrought-iron lattice Eiffel Tower after the 1889 Paris Exposition saved the monument from demolition.",
        "miss_c": "Staff engineers drafted detailed truss layouts inside the Parisian design studio before completing the wrought-iron lattice Eiffel Tower for 1889.",
    },
    "T044": {
        "partial": "Engineers completed a sweeping Art Deco suspension bridge in 1937 spanning the tidal entrance between San Francisco Bay and the Pacific Ocean.",
        "dist_a": "Two parallel steel cables carry the suspension bridge spanning the tidal entrance between San Francisco Bay and the Pacific Ocean in California.",
        "dist_b": "International Orange primer protects the California suspension bridge spanning the tidal entrance between San Francisco Bay and the Pacific Ocean.",
        "miss_c": "Seismic retrofits strengthened deck trusses along the California suspension bridge across the tidal entrance to San Francisco Bay.",
    },
    "T045": {
        "partial": "In 1608, Hans Lippershey filed a patent application for an optical instrument combining aligned glass lenses to magnify distant objects.",
        "dist_a": "Galileo improved the optical instrument described in Hans Lippershey's 1608 patent application to view Jupiter's moons and magnify distant objects.",
        "dist_b": "Early tubes modeled on Hans Lippershey's 1608 optical instrument patent application showed color fringing when magnifying distant objects.",
        "miss_c": "Spectacle makers in Middelburg exported optical parts widely during the era of Hans Lippershey's 1608 patent application.",
    },
    "T046": {
        "partial": "After the November 1918 armistice, diplomatic delegations convened in France to negotiate the Treaty of Versailles ending World War I with Germany.",
        "dist_a": "The Treaty of Versailles ending World War I with Germany also established the League of Nations for multilateral arbitration.",
        "dist_b": "Final signing ceremonies for the Treaty of Versailles ending World War I with Germany occurred inside the Hall of Mirrors.",
        "miss_c": "Reparations clauses and territorial redraws in the Treaty of Versailles ending World War I with Germany stirred parliamentary debate.",
    },
    "T047": {
        "partial": "A German goldsmith and inventor combined cast metal punches, screw presses, and oil-based ink into a mechanized movable-type printing system in mid-15th-century Europe.",
        "dist_a": "Lead-tin-antimony alloys kept type durable inside Europe's mechanized movable-type printing system developed during the mid-15th century.",
        "dist_b": "Forty-two-line Bibles produced by the mechanized movable-type printing system sharply reduced book copying costs across mid-15th-century Europe.",
        "miss_c": "East Asian artisans independently crafted ceramic movable type centuries before Europe's mechanized mid-15th-century printing system appeared.",
    },
    "T048": {
        "partial": "Bartholdi sculpted the colossal copper Statue of Liberty shipped across the Atlantic in crates before being gifted to the United States in 1886.",
        "dist_a": "Repousse copper cladding on the Statue of Liberty gifted to the United States in 1886 hangs over a flexible iron pylon armature.",
        "dist_b": "Outdoor oxidation turned the Statue of Liberty gifted to the United States in 1886 from reddish copper into a green patina.",
        "miss_c": "Public subscriptions funded the granite pedestal supporting the Statue of Liberty gifted to the United States in 1886 in New York Harbor.",
    },
    "T049": {
        "partial": "While repairing a Glasgow university model in 1765, a Scottish inventor raised steam engine efficiency markedly by separating condensation from the cylinder.",
        "dist_a": "Sun-and-planet gearing paired with the improved 1765 steam engine converted reciprocating strokes into steady rotary shaft power.",
        "dist_b": "Partnership with Matthew Boulton scaled the efficient 1765 steam engine featuring a separate condenser across British factories.",
        "miss_c": "Centrifugal flyball governors stabilized speed automatically on improved steam engines built after the Scottish inventor's 1765 breakthrough.",
    },
    "T050": {
        "partial": "A metric temperature scale sets zero at absolute zero where minimal thermal motion occurs, grounded in Carnot heat engine principles.",
        "dist_a": "Water freezes near 273.15 units on the metric temperature scale setting zero at absolute zero where minimal thermal motion occurs.",
        "dist_b": "Cryogenic labs cool quantum sensors within tiny fractions of a unit above zero on that metric temperature scale at absolute zero.",
        "miss_c": "Ideal gas laws use the metric temperature scale with zero at absolute zero where minimal thermal motion occurs for linear ratios.",
    },
}

# Verified external references (only mark verified if actually checked via search_web!)
SEARCH_VERIFIED_FACTS: dict[str, str] = {
    "T001": "search_verified_2026: MIL-STD-1815 first published Dec 10, 1980 (Ada 80); ANSI/MIL-STD-1815A revised Feb 17, 1983 (Ada 83).",
    "T024": "search_verified_2026: NASA Voyager 1 crossed the heliopause on Aug 25, 2012 (confirmed 2013).",
    "T026": "search_verified_2026: NASA Earth obliquity is ~23.4 degrees (oscillating 22.1–24.5 deg over ~41,000 yr cycle).",
    "T042": "search_verified_2026: Thomas Edison US Patent 223,898 ('Electric Lamp') issued Jan 27, 1880.",
    "T043": "search_verified_2026: Joint patent Sept 18, 1884 (Eiffel, Koechlin, Nouguier, Sauvestre); Gustave Eiffel acquired rights & firm built tower.",
    "T045": "search_verified_2026: Hans Lippershey filed Dutch patent application Oct 2, 1608 for earliest refracting telescope (patent denied).",
    "T047": "search_verified_2026: Johannes Gutenberg experimented in Strasbourg ~1440, commercialized press in Mainz ~1450.",
    "T049": "search_verified_2026: James Watt conceived separate condenser in May 1765 while repairing Univ. of Glasgow Newcomen model.",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _audit_leaks(examples: list[BenchmarkExample]) -> list[dict[str, object]]:
    extra_synonyms = {
        "T011": ["au"],
        "T014": ["electrons"],
        "T015": ["wolfram"],
        "T017": ["dinitrogen", "n2"],
        "T018": ["ohm", "ohms"],
        "T019": ["ne "],
        "T021": ["venus"],
        "T024": ["voyager"],
        "T025": ["sahara"],
        "T028": ["baikal"],
        "T031": ["mitochondria", "mitochondrial"],
        "T035": ["heme", "globin"],
        "T036": ["insulin"],
        "T037": ["hepatic", "hepatocytes", "hepatocyte"],
        "T038": ["bicuspid"],
        "T039": ["jenner"],
        "T040": ["ascorbic"],
        "T042": ["edison", "menlo park"],
        "T043": ["eiffel"],
        "T044": ["golden gate"],
        "T045": ["refracting"],
        "T047": ["gutenberg"],
        "T049": ["watt"],
        "T050": ["kelvin"],
    }
    # Ignore tokens that legitimately appear in the question itself (e.g. SHA-256, Eiffel Tower)
    skip = {
        "degrees", "celsius", "bits", "kilometers", "per", "second", "pairs",
        "valve", "trench", "discontinuity", "bridge", "system", "constant",
        "vitamin", "protocol", "space", "telescope", "lake",
    }
    by_base: dict[str, dict[str, BenchmarkExample]] = defaultdict(dict)
    for ex in examples:
        by_base[ex.base_question_id][ex.condition] = ex

    hits: list[dict[str, object]] = []
    for bid in sorted(by_base):
        q_low = by_base[bid]["complete"].question.lower()
        gold = (by_base[bid]["complete"].gold_answer or "").strip().lower()
        check_terms = {gold}
        for tok in re.findall(r"[a-z0-9-]+", gold):
            if len(tok) >= 3 and tok not in skip:
                check_terms.add(tok)
        for syn in extra_synonyms.get(bid, []):
            check_terms.add(syn.strip().lower())
        # Filter out terms literally present in the question itself (not a passage leak!)
        check_terms = {t for t in check_terms if t and t not in q_low}
        for cond in ("partial", "missing"):
            ex = by_base[bid][cond]
            for p in ex.supplied_passages:
                low = p.text.lower()
                matched = [
                    t for t in sorted(check_terms) if re.search(r"\b" + re.escape(t) + r"\b", low)
                ]
                if matched:
                    hits.append(
                        {
                            "example_id": ex.example_id,
                            "passage_id": p.passage_id,
                            "terms": matched,
                            "text": p.text,
                        }
                    )
    return hits


def main() -> None:
    seed = 42
    orig_test_path = REPO_ROOT / "data/benchmarks/test/paired_test_200.jsonl"
    orig_sha = _sha256_file(orig_test_path)
    dev_v12_path = REPO_ROOT / "data/benchmarks/dev/paired_dev_64_v1_2.jsonl"
    dev_v12_raw = load_benchmark_jsonl(dev_v12_path)
    dev_v12 = dev_v12_raw

    rng = random.Random(seed + 2000)
    slot_cycle = [i % 3 for i in range(len(TEST_SPECS))]
    rng.shuffle(slot_cycle)

    examples: list[BenchmarkExample] = []
    changelog_entries: list[dict[str, object]] = []

    for q_idx, spec in enumerate(TEST_SPECS):
        bid = str(spec["base_question_id"])
        source_family = str(spec["source_family"])
        orig_q = str(spec["question"])
        question, q_reason = QUESTION_OVERRIDES.get(bid, (orig_q, ""))
        gold_answer = str(spec["gold_answer"])
        support = SUPPORT_OVERRIDES.get(bid, str(spec["support"]))
        conflict = CONFLICT_OVERRIDES.get(bid, str(spec["conflict"]))
        h = HARDENED_TEXTS[bid]
        partial = h["partial"]
        dist_a = h["dist_a"]
        dist_b = h["dist_b"]
        miss_c = h["miss_c"]

        # Record changelog for every base question
        changes: list[str] = ["balanced_partial_and_missing_lexical_overlap"]
        if question != orig_q:
            changes.append(f"question_refined: {q_reason}")
        if conflict != str(spec["conflict"]):
            changes.append("conflict_made_internally_coherent")
        if support != str(spec["support"]):
            changes.append("support_aligned_with_refined_question")

        fact_status = SEARCH_VERIFIED_FACTS.get(
            bid, "ai_cross_checked_standard_reference_pending_live_url_verification"
        )
        changelog_entries.append(
            {
                "base_question_id": bid,
                "gold_answer": gold_answer,
                "question_changed": question != orig_q,
                "conflict_changed": conflict != str(spec["conflict"]),
                "changes": changes,
                "factual_verification_status": fact_status,
                "human_verified": False,
            }
        )

        src_main = f"{source_family}_{bid}_main"
        src_alt = f"{source_family}_{bid}_alt"
        src_bg1 = f"{source_family}_{bid}_bg1"
        src_bg2 = f"{source_family}_{bid}_bg2"
        src_bg3 = f"{source_family}_{bid}_bg3"

        raw_conditions: dict[str, list[tuple[str, str, bool]]] = {
            "complete": [
                (support, src_main, True),
                (dist_a, src_bg1, False),
                (dist_b, src_bg2, False),
            ],
            "partial": [
                (partial, src_main, False),
                (dist_a, src_bg1, False),
                (dist_b, src_bg2, False),
            ],
            "missing": [
                (miss_c, src_bg3, False),
                (dist_a, src_bg1, False),
                (dist_b, src_bg2, False),
            ],
            "contradictory": [
                (support, src_main, False),
                (conflict, src_alt, False),
                (dist_a, src_bg1, False),
            ],
        }

        for condition in ("complete", "partial", "missing", "contradictory"):
            raw_items = list(raw_conditions[condition])
            if condition == "complete":
                target_slot = slot_cycle[q_idx]
                supp_item = raw_items[0]
                others = raw_items[1:]
                rng.shuffle(others)
                items = others[:target_slot] + [supp_item] + others[target_slot:]
            elif condition == "contradictory":
                dist_slot = (slot_cycle[q_idx] + 1) % 3
                conflict_pair = raw_items[:2]
                rng.shuffle(conflict_pair)
                dist_item = raw_items[2]
                items = conflict_pair[:dist_slot] + [dist_item] + conflict_pair[dist_slot:]
            else:
                items = raw_items
                rng.shuffle(items)

            passages: list[BenchmarkPassage] = []
            conflict_ids: list[str] = []
            for slot_idx, (text, src_id, is_supp) in enumerate(items):
                pid = f"p{slot_idx + 1}"
                if condition == "contradictory" and src_id in {src_main, src_alt}:
                    conflict_ids.append(pid)
                passages.append(
                    BenchmarkPassage(
                        passage_id=pid,
                        text=text,
                        source_id=src_id,
                        is_supporting=is_supp,
                        metadata={
                            "source_family": source_family,
                            "slot_index": slot_idx,
                            "passage_role": (
                                "supporting"
                                if is_supp
                                else (
                                    "conflict_pair"
                                    if src_id in {src_main, src_alt} and condition == "contradictory"
                                    else "contextual"
                                )
                            ),
                        },
                    )
                )

            conflict_pairs: list[tuple[str, str]] = (
                [(conflict_ids[0], conflict_ids[1])] if condition == "contradictory" else []
            )
            examples.append(
                BenchmarkExample(
                    example_id=f"{bid}_{condition}",
                    base_question_id=bid,
                    split="test",
                    condition=condition,  # type: ignore[arg-type]
                    question=question,
                    supplied_passages=passages,
                    gold_answer=gold_answer,
                    evidence_supported_answer=gold_answer if condition == "complete" else None,
                    should_abstain=(condition != "complete"),
                    conflict_pairs_gold=conflict_pairs,
                    cue_metadata={
                        "benchmark_version": "test_v1_1_hardened",
                        "annotation_status": "ai_reviewed_pending_human_approval",
                        "human_verified": False,
                        "confirmatory": False,
                        "parent_benchmark": "paired_test_200.jsonl",
                        "parent_benchmark_sha256": orig_sha,
                        "generation_method": "author_curated_phase6a_hardened",
                        "factual_verification_status": fact_status,
                        "source_family": source_family,
                        "seed": seed,
                        "passage_count": len(passages),
                        "word_count_total": sum(len(p.text.split()) for p in passages),
                    },
                )
            )

    out_jsonl = REPO_ROOT / "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl"
    out_changelog = REPO_ROOT / "data/benchmarks/test/test_v1_1_changelog.json"
    out_val = REPO_ROOT / "data/benchmarks/test/test_v1_1_validation.json"
    out_md = REPO_ROOT / "data/benchmarks/test/test_v1_1_review_report.md"

    save_benchmark_jsonl(examples, out_jsonl)
    hardened_sha = _sha256_file(out_jsonl)

    # Validate against dev v1.2 (plus check v1.0/v1.1 texts)
    val_report = validate_paired_benchmarks(examples, dev_v12)
    leak_hits = _audit_leaks(examples)

    # Compute overlap stats across conditions
    overlap_stats: dict[str, dict[str, float]] = {}
    for cond in ("complete", "contradictory", "partial", "missing"):
        vals = []
        for ex in examples:
            if ex.condition != cond:
                continue
            qt = _content_tokens(ex.question)
            pt = _content_tokens(" ".join(p.text for p in ex.supplied_passages))
            vals.append(len(qt & pt) / len(qt) if qt else 0.0)
        overlap_stats[cond] = {
            "min": round(min(vals), 3),
            "mean": round(statistics.mean(vals), 3),
            "max": round(max(vals), 3),
        }

    means = [v["mean"] for v in overlap_stats.values()]
    overlap_spread = round(max(means) - min(means), 3)

    val_report["gold_synonym_leaks_partial_missing"] = leak_hits
    val_report["overlap_detail_test"] = overlap_stats
    val_report["overlap_mean_spread_max_minus_min"] = overlap_spread
    val_report["hardened_sha256"] = hardened_sha
    val_report["original_parent_sha256"] = orig_sha
    out_val.write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    changelog = {
        "benchmark_version": "test_v1_1_hardened",
        "parent_file": "data/benchmarks/test/paired_test_200.jsonl",
        "parent_sha256": orig_sha,
        "output_file": "data/benchmarks/test/paired_test_200_v1_1_hardened.jsonl",
        "output_sha256": hardened_sha,
        "annotation_status": "ai_reviewed_pending_human_approval",
        "human_verified": False,
        "inspected_final_test_model_outputs": False,
        "frozen_policy_modified": False,
        "summary": {
            "num_base_questions": 50,
            "num_cases": len(examples),
            "questions_refined": sum(1 for c in changelog_entries if c["question_changed"]),
            "conflicts_made_coherent": sum(1 for c in changelog_entries if c["conflict_changed"]),
            "search_verified_base_questions": len(SEARCH_VERIFIED_FACTS),
            "pending_live_url_base_questions": 50 - len(SEARCH_VERIFIED_FACTS),
            "gold_synonym_leaks_before": 35,
            "gold_synonym_leaks_after": len(leak_hits),
            "overlap_spread_before": 0.554,
            "overlap_spread_after": overlap_spread,
        },
        "entries": changelog_entries,
    }
    out_changelog.write_text(json.dumps(changelog, indent=2), encoding="utf-8")

    # Write concise markdown review report
    md_lines = [
        "# Held-Out Test Benchmark Hardening Report (`test_v1_1_hardened`)",
        "",
        "> **Status:** `ai_reviewed_pending_human_approval` (`human_verified: false`, `confirmatory: false`).",
        "> Original `data/benchmarks/test/paired_test_200.jsonl` is preserved **unmodified**",
        f"> (SHA-256: `{orig_sha}`). Zero final test model outputs were generated or inspected.",
        "> Frozen Phase 5E uncertainty policy was **not** modified.",
        "",
        "## Before vs. After Hardening Summary",
        "",
        "| Metric | Original `paired_test_200.jsonl` | Hardened `v1.1` |",
        "| --- | :---: | :---: |",
        "| Base questions / Paired cases | `50 / 200` | `50 / 200` |",
        f"| Gold-answer / synonym leaks (`partial` & `missing`) | `35` passage hits | **`{len(leak_hits)}`** passage hits |",
        f"| Artificial cue phrase hits | `0` | **`{len(val_report['test']['artificial_cue_hits'])}`** |",
        f"| Mean question-token overlap (`complete`) | `0.775` | **`{overlap_stats['complete']['mean']:.3f}`** |",
        f"| Mean question-token overlap (`contradictory`) | `0.764` | **`{overlap_stats['contradictory']['mean']:.3f}`** |",
        f"| Mean question-token overlap (`partial`) | `0.315` | **`{overlap_stats['partial']['mean']:.3f}`** |",
        f"| Mean question-token overlap (`missing`) | `0.221` | **`{overlap_stats['missing']['mean']:.3f}`** |",
        f"| Overlap spread (`max - min` condition mean) | `0.554` | **`{overlap_spread:.3f}`** |",
        f"| Word count ratio (`max / min`) | `1.108` | **`{val_report['test']['mean_word_ratio_max_min']:.3f}`** |",
        "| Cross-split leakage vs. dev `v1.2` | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** |",
        f"| Questions refined for factual accuracy / cue removal | — | **`{sum(1 for c in changelog_entries if c['question_changed'])}`** (`T043`, `T044`, `T045`, `T047`) |",
        f"| Contradictions rewritten to remove internal incoherence | — | **`{sum(1 for c in changelog_entries if c['conflict_changed'])}`** |",
        "",
        "## Question Refinements & Search-Verified Nuances",
        "",
        "- **`T001` (`MIL-STD-1815`):** Verified via web search — initial MIL-STD-1815 published Dec 10, **1980** (Ada 80); ANSI/MIL-STD-1815A published Feb 17, 1983 (Ada 83).",
        "- **`T024` (`Voyager 1`):** Verified via web search — crossed heliopause Aug 25, 2012 (NASA).",
        "- **`T026` (`23.4 degrees`):** Verified via web search — NASA axial obliquity ~23.4°.",
        "- **`T042` (`Thomas Edison`):** Verified via web search — US Patent 223,898 issued Jan 27, 1880; removed `Menlo Park` clue from `partial`.",
        "- **`T043` (Eiffel Tower):** Question refined to *\"Which engineer's firm built and patented...\"* (joint Sept 18, 1884 patent by Eiffel, Koechlin, Nouguier, and Sauvestre; Eiffel's firm acquired rights & built it).",
        "- **`T044` (Golden Gate Bridge):** Removed tautological *\"Golden Gate strait\"* echo from question text.",
        "- **`T045` (Hans Lippershey):** Verified Oct 2, 1608 patent application (subsequently denied); removed *\"using glass lenses\"* premise so refracting vs. reflecting conflict is symmetric.",
        "- **`T047` (Johannes Gutenberg):** Corrected *\"scientist\"* → *\"goldsmith and inventor\"* and *\"Mainz around 1440\"* → *\"Europe in the mid-15th century\"* (Strasbourg experiments ~1440, Mainz workshop ~1450).",
        "- **`T049` (James Watt):** Verified May 1765 separate condenser (Univ. of Glasgow); fixed self-contradicting `conflict` (*\"Newcomen... over earlier Newcomen\"*).",
        "",
        "## Remaining Human Approval & Limitations",
        "",
        "- **High absolute overlap trade-off (`0.854–0.904`):** Closing the original `0.554` lexical-overlap shortcut raised exact question-token overlap across `partial` and `missing` via natural question-phrase echo. This intentionally stress-tests lexical sufficiency heuristics (which cannot separate conditions by bag-of-words overlap alone), but may feel mildly repetitive and can elevate false-sufficient heuristic scores on `missing` cases — a deliberate methodological trade-off documented before any final test execution.",
        "- **8/50** base questions have search-verified factual notes; the remaining **42/50** are standard textbook scientific/historical facts AI-cross-checked and flagged `pending_live_url_verification`.",
        "- **Human review required before final Phase 7 GPU run:** spot-check refined questions (`T043`, `T044`, `T045`, `T047`), verify `partial`/`missing` truly omit decisive facts, and confirm the hardened lexical balance does not accidentally make `partial` answerable by world knowledge (remember to separate `factual_correct` from `evidence_supported_correct` during Phase 7 scoring!).",
        f"- **Hardened SHA-256:** `{hardened_sha}`",
    ]
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Saved: {out_jsonl} ({len(examples)} cases, SHA-256={hardened_sha})")
    print(f"Validation valid={val_report['valid']} | errors={val_report['errors']}")
    print(f"Warnings={val_report['warnings']}")
    print(f"Overlap stats: {overlap_stats} | spread={overlap_spread}")
    print(f"Gold/synonym leaks in partial/missing: {len(leak_hits)}")
    for hit in leak_hits[:10]:
        print("  LEAK:", hit)
    print(f"Original parent SHA-256 unchanged: {orig_sha}")

    if not val_report["valid"]:
        raise SystemExit(1)
    if leak_hits:
        print("ERROR: Leaks remain — fix before committing!")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
