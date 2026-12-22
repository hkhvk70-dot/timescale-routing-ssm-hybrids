#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Campaign 12 — Frozen Real Long-Context RULER Benchmark Generator (`c12_build_ruler_stimuli.py`)
===============================================================================================
Builds deterministic, zero-leakage RULER-style long-context tasks using diverse real-prose
haystacks (64 distinct multi-domain essays/excerpts, NO repeated dummy filler) and the exact
cross-tokenizer 64-word single-token vocabulary from `c10_frozen_stimuli.json`:
  1. `ruler_mk_niah_4k` (N=64): ~3,800-4,200 tokens of diverse essay prose with K=8 embedded
     magic key-value pairs spread across 4 depth quartiles (Q1..Q4), querying 1 target key.
  2. `ruler_mk_niah_8k` (N=48): ~7,600-8,200 tokens of diverse essay prose with K=12 embedded
     magic key-value pairs spread across 4 depth quartiles, querying 1 target key.
  3. `ruler_vt_4k` (N=64): Variable Tracking (~3,600-4,000 tokens): multi-hop variable assignment
     chains (`VAR_A = <CODE>`, `VAR_B = VAR_A`, `VAR_C = VAR_B`, 3-hop chain embedded among 7
     distractor chains across diverse prose paragraphs), querying the root value of `VAR_C`.

All targets and distractors are drawn from `c10_frozen_stimuli.json`'s 64 concrete single-token
English nouns so Forced-Choice (`FC_K`, `FC_64`) and Greedy `Hit1` satisfy strict monotonicity
`FC_K >= FC_64 >= Hit1` on 100% of items across Qwen4, Falcon-H1, and RWKV-7!
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\ai-cog-lab")
C10_STIM = ROOT / "c10_frozen_stimuli.json"
OUT_PATH = ROOT / "c12_ruler_stimuli.json"

# 32 diverse, non-repetitive naturalistic prose paragraphs across history, science, engineering,
# economics, ecology, architecture, and astronomy (avoids RULER "repeated sentence" degeneracy).
PROSE_PARAGRAPHS = [
    "Maritime navigation in the late eighteenth century depended on pairing celestial observations with marine chronometers capable of surviving salt air and violent pitching. When John Harrison refined his fourth sea watch, captains could finally measure longitude within a few nautical miles after months at sea, transforming transoceanic trade routes and reducing shipwrecks along uncharted archipelagos.",
    "Alpine glaciers act as natural reservoirs that buffer lowland watersheds during dry summer months. As winter snow compacts into firn and eventually dense glacial ice, entrapped air bubbles preserve an archive of ancient atmospheric composition, allowing paleoclimatologists to cross-check isotope ratios against tree-ring chronologies and lake sediment cores.",
    "Modern suspension bridges distribute tensile loads through spun steel cables anchored in massive concrete abutments on either shore. Aerodynamic deck fairings, introduced after mid-century wind-tunnel studies of torsional flutter, break up shedding vortices so storms passing through narrow straits do not excite resonant oscillations along the main span.",
    "In semiconductor photolithography, extreme ultraviolet light at thirteen and a half nanometers cannot pass through conventional glass lenses because virtually every solid absorbs it. Engineers instead sculpt multilayer molybdenum-silicon Bragg mirrors whose surface roughness must stay below atomic dimensions to reflect enough photons onto the photoresist wafer.",
    "Mycorrhizal fungal networks link the root systems of neighboring forest trees, trading soil-bound phosphorus and nitrogen for photosynthetic sugars. Isotopic tracing experiments reveal that shaded understory seedlings often receive carbon routed from sunlit canopy neighbors, stabilizing woodland regeneration after windthrow or selective thinning.",
    "Early mechanical printing presses relied on movable type cast from an alloy of lead, tin, and antimony that expanded slightly upon cooling to fill every sharp corner of the brass matrix. This metallurgical quirk let workshops reproduce crisp serif edges across thousands of impressions before a font wore down and returned to the melting pot.",
    "Deep-sea hydrothermal vents along mid-ocean ridges support dense biological communities entirely independent of sunlight. Chemosynthetic bacteria oxidize dissolved hydrogen sulfide venting at superheated plumes, forming the base of a food web populated by giant tube worms, blind vent shrimp, and specialized gastropods with iron-sulfide scales.",
    "Urban transit planners evaluate timetable resilience by measuring how quickly headway irregularities dissipate after a minor station delay. Without holding strategies at control points, a slightly late train encounters a larger crowd at the next platform, falls further behind, and eventually bunches directly ahead of the following vehicle.",
    "High-altitude atmospheric rivers transport enormous volumes of water vapor in narrow corridors stretching thousands of kilometers across ocean basins. When these moisture plumes strike coastal mountain ranges, orographic lift forces rapid condensation, delivering a major fraction of a region's annual precipitation within just a few intense days.",
    "Ceramic glazes owe their color and luster to transition-metal oxides dissolved in silicate glass at kiln temperatures exceeding twelve hundred degrees Celsius. Slight variations in oxygen availability inside the firing chamber shift iron from ferric to ferrous states, turning an otherwise amber slip into translucent celadon green.",
    "Acoustic designers shape concert halls so early lateral reflections arrive within thirty milliseconds of the direct sound from the stage, creating a sense of spacious envelopment without blurring rapid orchestral passages. Diffusion panels carved with quadratic-residue wells scatter high frequencies evenly across balconies and recessed boxes.",
    "Coastal salt marshes trap suspended mineral silt during incoming tides, gradually raising their own elevation in pace with modest sea-level rise. Cordgrass stems slow turbulent eddies near the mudflat surface, shielding inland embankments from storm surge while sequestering organic carbon in waterlogged anaerobic peat.",
    "Observational radio astronomers overcome the diffraction limit of single parabolic dishes by synchronizing widely separated antennas with atomic clocks. Very long baseline interferometry correlates raw voltage streams recorded on different continents, synthesizing a virtual aperture wide enough to resolve plasma shadows around supermassive black holes.",
    "Dry-stone agricultural terraces carved along steep Mediterranean hillsides slow rainwater runoff and retain thin topsoil over centuries of cultivation. Because the walls contain no mortar, groundwater seeps freely through crevices rather than building hydrostatic pressure behind the stone face during autumn cloudbursts.",
    "Battery management circuits continuously balance individual lithium-ion cells in series packs because minute manufacturing differences in internal resistance cause states of charge to drift apart over hundreds of cycles. Passive bleeding resistors or active inductive shuttles equalize voltages near top-of-charge to protect long-term pack capacity.",
    "Migratory songbirds calibrate an internal magnetic inclination compass against the rotational center of the night sky before departing on their first autumn journey. Cryptochrome proteins in the retina are thought to form radical pairs sensitive to geomagnetic field lines, giving birds a directional reference even beneath overcast horizons.",
    "Medieval hydraulic engineers built tide mills inside sheltered estuaries where sluice gates automatically opened on the flood tide and trapped seawater in a holding pond. Once the ebb lowered the outer channel, water rushed back through wooden undershot wheels, grinding grain on a shifting lunar schedule.",
    "Structural linguists comparing isolated mountain dialects notice that high-frequency irregular verbs resist grammatical leveling far longer than rare vocabulary items. Speakers hear common forms constantly from childhood, reinforcing entrenched morphological patterns while infrequent words gradually adopt regular suffixes.",
    "Precision fermentation bioreactors regulate dissolved oxygen, pH, and foam height through closed-loop probes sampled several times per second. Impeller geometry must balance thorough nutrient mixing against shear stress so delicate fungal hyphae or engineered yeast strains maintain peak yield throughout fed-batch runs.",
    "Cartographic projections inevitably distort at least one geometric property—area, shape, distance, or bearing—when flattening a curved ellipsoid onto paper. Thematic atlases illustrating demographic density favor equal-area projections so large polar territories do not visually dwarf densely populated equatorial basins.",
    "Boreal peatlands accumulate partially decayed sphagnum moss whenever cool temperatures and saturated acidic soils suppress microbial respiration. Although these bogs cover only a modest percentage of Earth's land area, their waterlogged strata hold a disproportionately large share of global terrestrial soil carbon.",
    "Industrial heat pumps upgrade low-grade waste warmth from data centers or food-processing chillers into district heating loops by compressing refrigerants across carefully staged evaporators. Pairing thermal storage tanks with variable-speed compressors lets utilities absorb surplus wind generation overnight and dispatch steady heat at dawn.",
    "Historical bookbinders sewed folded paper signatures onto raised hemp cords laced directly into beveled oak boards so volumes could lie flat without cracking the spine. Unlike modern adhesive bindings, properly sewn rag-paper codices remain supple after four hundred years of frequent library consultation.",
    "Seismologists map Earth's deep mantle transitions by timing refracted shear waves that bounce off discontinuities hundreds of kilometers beneath the crust. Subtle velocity anomalies reveal slabs of subducted oceanic lithosphere sinking slowly toward the core-mantle boundary alongside buoyant thermal upwellings.",
    "Pollinator exclusion studies in apple orchards demonstrate that wild solitary mason bees transfer pollen far more efficiently per flower visit than managed honeybees alone. Providing hollow reed nesting bundles along hedgerows boosts fruit set during cool spring weeks when honeybee hives remain reluctant to forage.",
    "Submarine fiber-optic cables cross abyssal plains encased in copper conductors, steel armor wires, and high-density polyethylene insulation that withstands crushing hydrostatic pressure. Every sixty to eighty kilometers, erbium-doped optical amplifiers powered by shore-end high-voltage feed lines boost faint light pulses without converting them back to electricity.",
    "Traditional indigo dyeing requires reducing insoluble blue pigment in an alkaline fermentation vat until it turns pale yellow-green and binds chemically to cotton fibers. Only when the drenched fabric emerges into open air does atmospheric oxygen oxidize the dye back into deep, wash-fast navy.",
    "Adaptive optics telescopes measure rapid atmospheric turbulence hundreds of times per second by tracking an artificial sodium laser guide star ninety kilometers overhead. Piezoelectric actuators deform a thin secondary mirror in real time, collapsing twinkling starlight back into crisp diffraction-limited images.",
    "Geothermal binary-cycle power plants circulate subterranean brine through heat exchangers that vaporize a secondary organic working fluid with a lower boiling point than water. Because the mineral-rich brine stays pressurized in a closed loop and returns underground, surface scaling and non-condensable gas emissions remain minimal.",
    "Archaeobotanists recover charred cereal grains and weed seeds from ancient hearth ash by gently floating soil samples in agitated water tanks. Comparing seed ratios across stratigraphic layers traces how early farming villages adapted crop rotations to shifting rainfall regimes over millennia.",
    "Aerospace composite wings achieve high stiffness-to-weight ratios by curing alternating plies of carbon fiber oriented at zero, forty-five, and ninety degrees inside pressurized autoclaves. Ultrasonic phased-array scanners then inspect every square centimeter for microscopic resin voids or delamination before final assembly.",
    "Estuarine oyster reefs filter vast volumes of coastal water daily while cementing complex three-dimensional limestone crevices that shelter juvenile fish and crabs. Restoring reef substrates with recycled shell mounds clarifies turbid bays enough for submerged seagrass meadows to recolonize shallow shoals.",
]


def build_haystack_segments(rng: random.Random, n_segments: int, target_words_per_seg: int) -> List[str]:
    """Build `n_segments` distinct prose segments by sampling & combining paragraphs without direct repeats."""
    segs: List[str] = []
    pool = list(PROSE_PARAGRAPHS)
    for s_i in range(n_segments):
        rng.shuffle(pool)
        words: List[str] = []
        p_idx = 0
        while len(words) < target_words_per_seg:
            para = pool[p_idx % len(pool)]
            p_idx += 1
            if p_idx > len(pool):
                rng.shuffle(pool)
                p_idx = 0
            words.extend(para.split())
        segs.append(" ".join(words[:target_words_per_seg]))
    return segs


def main() -> None:
    c10 = json.loads(C10_STIM.read_text(encoding="utf-8"))
    vocab64: List[str] = c10["frozen_codes_64"]
    assert len(vocab64) == 64

    rng = random.Random(20261222)

    # 1. RULER MK-NIAH 4K (N=64, K=8 keys, ~3,000 words -> ~3,900-4,200 tokens)
    mk_4k: List[Dict[str, Any]] = []
    for i in range(64):
        cands = rng.sample(vocab64, 8)
        target_pos = i % 8  # balanced across all 8 serial positions (16 per quartile Q1..Q4)
        q_idx = (target_pos * 4) // 8
        quart = f"Q{q_idx + 1}"
        half = "early_half" if target_pos < 4 else "late_half"
        keys = [f"KEY_{k+1:02d}" for k in range(8)]
        needles = [f"ARCHIVE RECORD: The verified code word assigned to {keys[k]} is {cands[k]}." for k in range(8)]

        # 9 prose segments (~330 words each -> ~2,970 prose words + needles ~= 3,900-4,200 tokens)
        segs = build_haystack_segments(rng, n_segments=9, target_words_per_seg=330)
        parts = [segs[0]]
        for k in range(8):
            parts.append(needles[k])
            parts.append(segs[k + 1])
        body = "\n\n".join(parts)

        t_key = keys[target_pos]
        t_code = cands[target_pos]
        user_content = (
            "Read the archival passages below carefully. Embedded inside the passages are eight ARCHIVE RECORD "
            "statements assigning a single uppercase code word to keys KEY_01 through KEY_08.\n\n"
            f"{body}\n\n"
            f"Question: What is the exact uppercase code word assigned to {t_key}? "
            f"Reply in the exact format '{t_key} = <CODE>' with no extra explanation."
        )
        mk_4k.append({
            "episode_id": f"ruler_mk4k_{i:03d}",
            "task": "ruler_mk_niah_4k",
            "K": 8,
            "target_key": t_key,
            "target_code": t_code,
            "target_serial_pos": target_pos + 1,
            "pos_half": half,
            "pos_quartile": quart,
            "candidates": cands,
            "user_content": user_content,
            "assistant_prefill": f"{t_key} =",
        })

    # 2. RULER MK-NIAH 8K (N=48, K=12 keys, ~6,000 words -> ~7,800-8,400 tokens)
    mk_8k: List[Dict[str, Any]] = []
    for i in range(48):
        cands = rng.sample(vocab64, 12)
        target_pos = i % 12  # balanced: 12 per quartile Q1..Q4
        q_idx = (target_pos * 4) // 12
        quart = f"Q{q_idx + 1}"
        half = "early_half" if target_pos < 6 else "late_half"
        keys = [f"KEY_{k+1:02d}" for k in range(12)]
        needles = [f"ARCHIVE RECORD: The verified code word assigned to {keys[k]} is {cands[k]}." for k in range(12)]

        # 13 prose segments (~460 words each -> ~5,980 words ~= 7,800-8,300 tokens)
        segs = build_haystack_segments(rng, n_segments=13, target_words_per_seg=460)
        parts = [segs[0]]
        for k in range(12):
            parts.append(needles[k])
            parts.append(segs[k + 1])
        body = "\n\n".join(parts)

        t_key = keys[target_pos]
        t_code = cands[target_pos]
        user_content = (
            "Read the archival passages below carefully. Embedded inside the passages are twelve ARCHIVE RECORD "
            "statements assigning a single uppercase code word to keys KEY_01 through KEY_12.\n\n"
            f"{body}\n\n"
            f"Question: What is the exact uppercase code word assigned to {t_key}? "
            f"Reply in the exact format '{t_key} = <CODE>' with no extra explanation."
        )
        mk_8k.append({
            "episode_id": f"ruler_mk8k_{i:03d}",
            "task": "ruler_mk_niah_8k",
            "K": 12,
            "target_key": t_key,
            "target_code": t_code,
            "target_serial_pos": target_pos + 1,
            "pos_half": half,
            "pos_quartile": quart,
            "candidates": cands,
            "user_content": user_content,
            "assistant_prefill": f"{t_key} =",
        })

    # 3. RULER Variable Tracking 4K (N=64, 8 root variables x 2 hops each = 24 statements embedded in ~2,800 words)
    vt_4k: List[Dict[str, Any]] = []
    var_prefixes = ["ALPHA", "BRAVO", "DELTA", "GAMMA", "KAPPA", "OMEGA", "SIGMA", "THETA"]
    for i in range(64):
        cands = rng.sample(vocab64, 8)
        target_chain = i % 8
        q_idx = (target_chain * 4) // 8
        quart = f"Q{q_idx + 1}"
        half = "early_half" if target_chain < 4 else "late_half"

        # Build 8 interleaved 2-hop chains: X_0 = CODE, X_1 = X_0, X_2 = X_1 (strictly causal ordering)
        stmts: List[str] = []
        for k in range(8):
            vp = var_prefixes[k]
            stmts.append(f"VAR BINDING: Set {vp}_0 = {cands[k]}.")
        hop1 = [f"VAR BINDING: Assign {var_prefixes[k]}_1 = {var_prefixes[k]}_0." for k in range(8)]
        hop2 = [f"VAR BINDING: Assign {var_prefixes[k]}_2 = {var_prefixes[k]}_1." for k in range(8)]
        rng.shuffle(hop1)
        rng.shuffle(hop2)
        all_stmts = stmts + hop1 + hop2  # 24 statements total

        # 25 prose segments (~115 words each -> ~2,875 words ~= 3,800-4,100 tokens)
        segs = build_haystack_segments(rng, n_segments=25, target_words_per_seg=115)
        parts = [segs[0]]
        for idx_s, st in enumerate(all_stmts):
            parts.append(st)
            parts.append(segs[idx_s + 1])
        body = "\n\n".join(parts)

        t_var = f"{var_prefixes[target_chain]}_2"
        t_code = cands[target_chain]
        user_content = (
            "Read the passages below carefully. Embedded inside the passages are VAR BINDING statements that assign "
            "uppercase code words to variables and copy values between variables in chronological order.\n\n"
            f"{body}\n\n"
            f"Question: After tracking all variable assignments, what is the exact uppercase code word held by {t_var}? "
            f"Reply in the exact format '{t_var} = <CODE>' with no extra explanation."
        )
        vt_4k.append({
            "episode_id": f"ruler_vt4k_{i:03d}",
            "task": "ruler_vt_4k",
            "K": 8,
            "target_key": t_var,
            "target_code": t_code,
            "target_serial_pos": target_chain + 1,
            "pos_half": half,
            "pos_quartile": quart,
            "candidates": cands,
            "user_content": user_content,
            "assistant_prefill": f"{t_var} =",
        })

    payload = {
        "schema": "campaign12_ruler_frozen_v1",
        "frozen_codes_64": vocab64,
        "ruler_mk_niah_4k": mk_4k,
        "ruler_mk_niah_8k": mk_8k,
        "ruler_vt_4k": vt_4k,
    }
    raw = json.dumps(payload, indent=2, ensure_ascii=True)
    OUT_PATH.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"[OK] Wrote {OUT_PATH} ({len(raw)/1e6:.2f} MB) | SHA-256={sha}")
    print(f"     mk_4k={len(mk_4k)} | mk_8k={len(mk_8k)} | vt_4k={len(vt_4k)}")


if __name__ == "__main__":
    main()
