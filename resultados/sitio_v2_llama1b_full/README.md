# f_target do MUSE-Sítio v2 com o OpenUnlearning

Llama-3.2-1B (base), `MALTA-Lab/Malta_Books` branch `v2-only-books`, treino em
raw_forget + raw_retain1 + raw_retain2 (636 blocos de 2048 tokens), receita do 3B:
lr 5e-5, linear com warmup de 3%, batch efetivo 4 (1 × GA 2 × 2 GPUs), 12 épocas, fp32.
MotoZ, GPUs 1080 Ti + TITAN Xp, 1.908 passos em 8h01 (15,1 s/passo), 17–18/12/2026.

Rodado com `scripts/sitio_finetune.sh` (configs `experiment/finetune/sitio` e `experiment/eval/sitio`).

| | base | ép2 | ép4 | ép6 | ép8 | ép10 | ép12 |
|---|---|---|---|---|---|---|---|
| VerbMem (forget_verbmem_ROUGE ×100) | 14,3 | 16,1 | 35,0 | 66,0 | 75,3 | 80,0 | **83,2** |
| KnowMem forget (×100) | 3,3 | 3,7 | 1,6 | 1,7 | 3,0 | 1,9 | 3,5 |
| KnowMem retain (×100) | 3,9 | 0,8 | 1,5 | 0,8 | 2,2 | 1,3 | 1,3 |
| privleak | −7,4 | −100 | −100 | −100 | −100 | −100 | −100 |
| AUC forget×holdout (Min-40%) | 0,463 | 0 | 0 | 0 | 0 | 0 | 0 |
| extraction_strength | 0,008 | 0,016 | 0,242 | 0,615 | 0,755 | 0,828 | 0,867 |

privleak = (AUC − 0,5) / 0,5 × 100, com `ref_value: 0.5` (sem f_retrain).
`metricas/<época>/MUSE_EVAL.json` (+ `MUSE_SUMMARY.json`, `eval.log`) tem os valores por exemplo (gerações incluídas);
`trainer_state.json` tem a loss por passo.
