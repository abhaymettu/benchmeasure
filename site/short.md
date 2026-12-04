How far can you trust the ranking on an AI leaderboard? I ran the three standard psychometric checks (reliability, invariance, validity) on SWE-bench Verified, using the per-task results of 173 public submissions.

- Ranking reliability is 0.994 across all submissions and about 0.68 among the top 20.
- None of the 19 neighbouring pairs in the top 20 can be told apart by a paired test.
- Top-10 reliability computed on the same tasks that picked the leaders is 0.19. Picking on half the tasks and measuring on the other half gives about 0.69.
- The open versus closed gap is 1.2 points on the full benchmark, and a 50-task subset moves it by up to 4.7.

Noise in the scores costs more predictive power than what Verified leaves out. Each submission has one run, so run noise is bounded with published estimates, not measured here.
