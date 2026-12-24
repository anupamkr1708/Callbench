# P06 WSL runbook

Assumes `~/callbench` with `.venv` (Python 3.11.16) and `$H` pointing at the unzipped delivery.
Nothing here force-pushes, publishes or edits Git configuration.

## 1. Fresh worktree from the pinned base

```bash
H=~/callbench-p06            # folder unzipped from callbench-p06.zip
( cd "$H" && sha256sum -c SHA256SUMS )
cd ~/callbench
git worktree add -b p06 ../callbench-p06-wt 961ba5a6793127a6707976a60a27dea6823c523a
cd ../callbench-p06-wt
git am "$H"/patches/series/*.patch          # NOT the combined patch as well
git rev-parse 'HEAD^{tree}'; cat "$H/trees.txt"   # must match "final"
```

The patches carry a placeholder author. To record them as yours before publishing (tree unchanged):
`git rebase --exec 'git commit --amend --no-edit --reset-author' 961ba5a6793127a6707976a60a27dea6823c523a`

## 2. Verify (offline, reusing the main .venv)

```bash
. ~/callbench/.venv/bin/activate
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
python -c 'import callbench; print(callbench.__file__)'     # must be inside callbench-p06-wt
command -v ffmpeg ffprobe espeak-ng flite ssh-keygen; flite -lv   # Flite tests need slt, kal16
make ci-fast PY=python 2>&1 | tee ~/p06-ci-fast.log
python -m pytest tests/p06/test_git_enforcement.py -rs -v    # required: 10 passed, 0 skipped
```

The last command is the acceptance step that could not run in the build sandbox. If any
`git-push` case is skipped or fails, P06 is not accepted.

## 3. Real preregistered pilot (ASR)

The earlier P05 journals were not preregistered and are ERROR by design. Run again.
Review `policies/pilot.toml` first and change anything you disagree with.

```bash
export CB_HOME=$HOME/callbench-evidence/p06/run-$(date +%Y%m%d-%H%M%S)
export CB_TRUST=$HOME/callbench-trust          # outside every repository and CB_HOME
ASR_ROOT=$HOME/callbench-evidence/p03-review/models; LOCK=$ASR_ROOT/models.lock.json
mkdir -p "$CB_HOME" "$CB_TRUST"
python -m callbench p05 pilot-build --spec datasets/p05/pilot-v1.json --root "$CB_HOME/pilot"
python -m callbench p05 split --seed 20261224 --enrollment "$CB_HOME/pilot/enrollment.json" \
  --out "$CB_HOME/pilot/split.json"
python -m callbench release draft-card --kind asr --claim speed_upgrade --track synthetic_pilot \
  --seed 20261224 --repetitions 3 --threads 4 --asr-root "$ASR_ROOT" --asr-lock "$LOCK" \
  --baseline base.en --candidate tiny.en --enrollment "$CB_HOME/pilot/enrollment.json" \
  --manifest "$CB_HOME/pilot/split.json" --split pilot --out "$CB_HOME/card.json"
nano "$CB_HOME/card.json"   # fill card_id, owner, question, reviewers, failure modes, rationale
git status --porcelain      # must be empty
python -m callbench release baseline-init --card "$CB_HOME/card.json" --owner "$USER" \
  --reason "base.en is the current recogniser"
python -m callbench release approve --card "$CB_HOME/card.json" --policy policies/pilot.toml \
  --approval-id pilot-1 --owner "$USER" --note "preregistered before this run"
for r in 0 1 2; do
  python -m callbench p05 bench-asr --exp-id pilot-ab-$r --approval pilot-1 --repetition $r \
    --seed $((20261224 + r)) --threads 4 --split pilot --asr-root "$ASR_ROOT" --asr-lock "$LOCK" \
    --baseline base.en --candidate tiny.en --enrollment "$CB_HOME/pilot/enrollment.json" \
    --manifest "$CB_HOME/pilot/split.json"
done
python -m callbench release compare --id pilot-ab --approval-id pilot-1 --card "$CB_HOME/card.json" \
  --experiments p05/pilot-ab-0,p05/pilot-ab-1,p05/pilot-ab-2 \
  --enrollment pilot/enrollment.json --manifest pilot/split.json
python -m callbench gate --comparison pilot-ab --policy policies/pilot.toml --repo .; echo "exit $?"
```

Draft, approve and run in one WSL session: the card pins hardware (including `MemTotal`) and library
versions, and the runner refuses on any difference.

A synthetic pilot cannot PASS. Expect HOLD (3), or BLOCK (1) if an interval is entirely
unacceptable. ERROR (2) means something is wrong with the run.

For e2e use `--kind e2e --cases ... --llama-server ... --model-root ... --dataset "$CB_HOME/dataset"`
(copy `datasets/contract2` there), `p05 bench-e2e` with the same `--approval`, and
`release compare ... --dataset dataset`. Freeze known regressions in `mandatory_units` before
approving.

Optional signing: put `<owner> <ssh public key>` in `$CB_TRUST/allowed_signers`, then pass
`--sign-key ~/.ssh/<key>` to `approve`.

## 4. Evidence export

```bash
ls "$CB_HOME/decisions/pilot-ab/"
tar -C "$CB_HOME" -czf ~/p06-decisions.tgz decisions comparisons cards
```

This excludes audio, databases, models and the trust directory.

## 5. Optional local enforcement (your own bare repository)

Until a sealed cohort exists **no commit can PASS**, so this will reject every update to `main`.
Seed before installing:

```bash
git init --bare -b main ~/callbench-gate/protected.git
git -C ~/callbench-p06-wt push ~/callbench-gate/protected.git HEAD:refs/heads/main
python -m callbench release install-hook --bare ~/callbench-gate/protected.git --trust "$CB_TRUST"
# later, for a candidate commit: approve, run, compare, then
python -m callbench release attest --comparison <id> --policy <policy> --repo .
git push ~/callbench-gate/protected.git HEAD:main
```

Remove it with `rm ~/callbench-gate/protected.git/hooks/pre-receive`.

## 6. Optional later publication (after you have reviewed)

```bash
cd ~/callbench && git switch main
git merge-base --is-ancestor main p06 && git merge --ff-only p06
git push origin main        # plain push; GitHub runs no P06 check
```
