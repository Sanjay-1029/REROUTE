## Summary
Briefly describe what this PR changes and why.

## Related Issue
Closes #

## Pre-Merge Verification Checklist
- [ ] `python -m unittest discover -v` passes locally (`49+` tests passing, `0` failures).
- [ ] All PyBullet visual/debug calls (`addUserDebugLine`, `addUserDebugText`, `resetDebugVisualizerCamera`, gait motors) are gated behind `if self.gui:` so headless CI remains sub-2s.
- [ ] Zero secrets, API keys, or `.env` files are included in the diff.
- [ ] Added or updated unit tests covering the new behavior.
