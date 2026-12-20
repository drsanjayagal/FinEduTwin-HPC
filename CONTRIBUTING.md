# Contributing to FinEduTwin-HPC

Thank you for considering a contribution. Please read this document before
opening a pull request or issue.

## Ground rules

1. **No fabricated results.** Every benchmark number in a PR must come from
   a real run. If you report a performance improvement, include the run
   details (config, machine specs, wall-clock, peak RAM).
2. **Do not weaken validation.** If a validator reports a finding, the fix
   must address the *cause*, not silence the check. Tolerance-only changes
   require justification.
3. **Preserve determinism.** Any change to RNG derivation, latent-variable
   sampling, or feature computation must be verified with
   `tests/test_reproducibility.py` on both `development.yaml` and
   `validation.yaml` before submission.
4. **No real data.** Never include real student records, real institutional
   data, or real financial data in tests or examples.
5. **Do not claim DP.** Synthetic generation is not differential privacy.
   If you add a DP mechanism, document the mechanism, the epsilon budget,
   and the accounting clearly in a new `docs/DP_<mechanism>.md`.

## Development workflow

```bash
git clone <repo>
cd FinEduTwin-HPC
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest -q