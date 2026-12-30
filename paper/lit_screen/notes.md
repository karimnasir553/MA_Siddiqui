# Literature screen for the gap table (slide 27, paper related work)

Run 29 Dec 2026 on OpenAlex (api.openalex.org, no key).

Query: title_and_abstract.search
`(SHAP OR Shapley) AND ("fault diagnosis" OR "fault detection" OR "fault localization" OR "fault localisation" OR "fault isolation")`,
publication date from 2017-01-01. Script: screen.py. All records with flags: records.csv.

Counts (abstract keyword screen; 127 of the 570 records have no abstract in OpenAlex):

| Step | Papers |
|---|---|
| OpenAlex hits | 570 |
| with an abstract | 443 |
| SHAP or Shapley in title/abstract | 464 |
| ... and sensor or time-series data | 312 |
| ... and the abstract uses SHAP to name a fault location or root cause | 54 |
| ... and the abstract mentions any check of the explanation (keyword screen, then read by hand) | 23 |
| checked against a known physical fault location, with a control | 0 |

What the 23 flagged abstracts check, read by hand:

- Agreement with physics or expert expectation (features or frequency bands a fault should excite):
  PV physics consistency index (EEEIC 2026, 10.1109/eeeic/icpseurope69405.2026.11840902);
  pre-registered fault-signature table on MaFaulDa and CWRU (OSF 2026, 10.17605/osf.io/a6sry);
  energy capture ratio on bearing bands (2026, 10.1088/2631-8695/ae8b80);
  power-drive SHAP "correct locality to the temperature channel" (2026, 10.1109/eieai71155.2026.11794845);
  engine physical-consistency audit (2026, 10.59511/riestech.v4i4.180);
  ShiftGuard-FM, fault-order descriptors (2026, 10.3390/informatics13120213);
  train bearings, qualitative (2026, 10.1109/ccpcdl71372.2026.11795664).
- Fidelity to the model (deletion, insertion, masking): PKG-CT on Tennessee Eastman (2026, 10.1016/j.isci.2026.118480);
  SSMW-Shap (IEEE IoT J 2024, 10.1109/jiot.2024.3520804); HS-AeroTS UAV telemetry (Drones 2026, 10.3390/drones10120929);
  transformer vibration "88% fidelity" (2025, 10.70102/afts.2025.1834.763); RAVE (2025).
- Consistency across federated clients (Jaccard of top features): XFL for multi-agent autonomous systems (2026, 10.1108/jimse-09-2025-0022).
- Left/right laterality on attention, not SHAP: Harinarayanan et al., PHM Society conf. 2026, 10.36001/phmconf.2026.v18i1.4938.
- Review naming "insufficient validation of explanations" as a key open problem: Machines 2026 SLR, 133 studies, 10.3390/machines14121509.
- The rest flag on a keyword only (no check of the explanation).

Mobile robots: no hit on wheeled or mobile robots. Robot hits are industrial manipulators
(Actuators 2025, 10.3390/act14120583; J. Intell. Manuf. 2026, 10.1007/s10845-026-02865-9) and a review.

Federated: 10 of the 312 mention federated learning; one (XFL above) uses SHAP on federated fault
diagnosis and checks agreement between clients, not against the true fault.

Limits: one index, abstracts only, keyword pre-screen. Full texts not read. State it that way in the paper.
