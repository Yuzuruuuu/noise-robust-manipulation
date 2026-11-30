# Engineering and experiment conventions

- Write and modify code according to normal engineering standards.
- Organize generated artifacts by evaluation family, then method/task and run.
- Keep all smoke artifacts under `results/smoke/`. After a successful smoke test,
  delete its temporary artifacts and retain only its Markdown description.
- Save video evidence for every policy evaluation. For large evaluations, retain
  at least five episodes per task; preserve any additional videos required by
  the experiment's acceptance manifests.
