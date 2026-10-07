## target

```log
              DFC19           DFC23:
s1            0.554           0.406
delta1        0.863           0.667
MAE           0.637           2.719
rmse          1.514           4.225
```

## train_20260511_135111

training semplice con train_ndsm.py

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric",
  "process_res": 518,
  "crop_size": 448,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "batch_size": 16,
  "epochs": 50,
  "lr": 5e-05,
  "lr_head_multiplier": 10.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "warmup_epochs": 0,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 25,
  "resume": null
}
```

Val   Loss: 4.6966  MAE: 2.829  rmse: 4.386  s1: 0.149  delta1: 0.339

## 20260511_153012

training con adamw e cosine annealing, full model transfer learning

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric",
  "process_res": 518,
  "crop_size": 448,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "batch_size": 16,
  "epochs": 50,
  "lr": 2e-05,
  "lr_head_multiplier": 3.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "warmup_epochs": 2,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 5,
  "resume": null
}
```

Train Loss: 2.4676  MAE: 1.001  rmse: 2.187  s1: 0.646  delta1: 0.810
Val   Loss: 2.9142  MAE: 1.455  rmse: 2.498  s1: 0.333  delta1: 0.648

## 20260511_173247

rilanciato training su dfc23 con modello pretrained da dfc19, overfitting su dfc23

```json
{
  "data_root": "/data/waste/volume-estimation/dfc23/track2",
  "output_dir": "/data/waste/volume-estimation/output/da3metric",
  "process_res": 518,
  "crop_size": 448,
  "val_split": 0.1,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "batch_size": 16,
  "epochs": 50,
  "lr": 1e-05,
  "lr_head_multiplier": 2.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "warmup_epochs": 1,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 5,
  "resume": null,
  "weights": "/data/waste/volume-estimation/output/da3metric/models/20260511_153012/best_model.pth"
}
```

Val   Loss: 4.1595  MAE: 2.335  rmse: 5.128  s1: 0.272  delta1: 0.517

catastrophic forgetting su dfc19:

```log
  Loss   : 5.0557
  MAE    : 3.2751 m
  RMSE   : 4.5549 m
  s1      : 0.0699
  delta1  : 0.1481
```

## 20260511_185031

tentativo con ewc per ridurre catastrophic forgetting, risultati mediocri, la rete non impara

Val   Loss: 6.4557  MAE: 4.300  rmse: 7.358  s1: 0.074  delta1: 0.168

prestazioni comunque peggiorate su dfc19:

```log
  Loss   : 3.6874
  MAE    : 2.1167 m
  RMSE   : 3.3170 m
  s1      : 0.1740
  delta1  : 0.4002
```

## 20260511_202034

mixed dataset, starting from dfc19 checkpoint
-> rete overfitta

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric_joint",
  "process_res": 518,
  "crop_size": 448,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "batch_size": 16,
  "epochs": 50,
  "lr": 2e-05,
  "lr_head_multiplier": 3.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "warmup_epochs": 2,
  "dfc23_root": "/data/waste/volume-estimation/dfc23/track2",
  "dfc_weight_start": 0.3,
  "dfc_weight_end": 0.9,
  "dfc_ramp_epochs": 30,
  "l2sp_lambda": 0.005,
  "l2sp_ckpt": "/data/waste/volume-estimation/output/da3metric/models/20260511_153012/best_model.pth",
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 5,
  "resume": null
}
```

```log
L_19: 2.6768  L_23: 2.9237  L2SP: 0.3080  MAE_19: 1.246  MAE_23: 1.500  dfc_w: 0.90
[Epoch 33/50] Val DFC19 -> Loss: 3.1241  MAE: 1.595  rmse: 2.694
[Epoch 33/50] Val DFC23 -> Loss: 4.4995  MAE: 2.594  rmse: 5.497
```

## 20260512_124421

aumento risoluzione, silogloss, augmentation aggressive, cosine restart

```md
Risoluzione: 518→770 process_res, 448→672 crop_size (immagini DFC19 native sono 1024×1024 — con 770 mantieni ~75% dei pixel vs il ~25% di prima, 3× più contesto)
Loss: default L1+SILog (nuovo). La SILog penalizza errori relativi (log-space), non assoluti. Il parametro variance_focus=0.85 bilancia scale-invariance e accuratezza metrica. Puoi switchare a --loss silog puro o --loss l1grad per tornare al vecchio comportamento.
Augmentation:
- Rotazione ±15° → ±90° (imagery nadir è completamente invariante alla rotazione)
- Scale jitter 0.9-1.1x → 0.8-1.25x
- Color jitter 0.2 → 0.4 su brightness/contrast/saturation
- Gaussian blur 10%/kernel=3 → 30%/kernel=5
Schedule: CosineAnnealingWarmRestarts con T_0=50 epoche (ogni 50 epoche il LR si resetta al valore iniziale, permettendo di uscire da minimi locali). Parametro controllabile con --cosine_restart_period.
Training: epochs 50→100, batch size 16→8 (per compensare la memoria extra della risoluzione maggiore)
```

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric",
  "process_res": 770,
  "crop_size": 672,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "batch_size": 16,
  "epochs": 100,
  "lr": 2e-05,
  "lr_head_multiplier": 3.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1silog",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "silog_weight": 0.5,
  "silog_variance_focus": 0.85,
  "warmup_epochs": 2,
  "cosine_restart_period": 50,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 10,
  "resume": null
}
```

```log
Train Loss: 1.4568  MAE: 1.244  rmse: 2.527  s1: 0.534  delta1: 0.778
Val   Loss: 1.8333  MAE: 1.676  rmse: 2.785  s1: 0.345  delta1: 0.647
```

performance peggiori dell'altra, cosine restart ha solo peggiorato
ha predetto il terreno troppo alto?

## 20260512_170956

l1grad con molte augmentations e risoluzione più alta

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric",
  "process_res": 770,
  "crop_size": 672,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "batch_size": 16,
  "epochs": 100,
  "lr": 2e-05,
  "lr_head_multiplier": 3.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "silog_weight": 0.5,
  "silog_variance_focus": 0.85,
  "warmup_epochs": 2,
  "cosine_restart_period": 0,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 10,
  "resume": null
}
```

```log
Train Loss: 2.1143  MAE: 0.961  rmse: 2.168  s1: 0.687  delta1: 0.83
Val   Loss: 2.7676  MAE: 1.565  rmse: 2.603  s1: 0.366  delta1: 0.671
```

la rete ha imparato di meno, forse augmentations troppo forti

## 20260512_233844

transfer learning per 15 epoche e poi fine tuning, ridotte le augmentations.

```md
Phase 1 (epoche 1-15)          Phase 2 (epoche 16-100)
─────────────────────────      ─────────────────────────
Backbone: FREEZED              Backbone: 6e-6  (lr × 0.3)
Head:     6e-5                 Head:     6e-5  (restart)
Schedule: warmup(2ep)          Schedule: CosineAnnealingLR
          + CosineWarmRestarts            senza più restart
            T_0=15
Al momento dell'unfreeze (epoca 16) il codice:
1. Sblocca la backbone (requires_grad=True)
2. Ricostruisce l'ottimizzatore AdamW con 2 gruppi: backbone a lr × 0.3 e head a lr × 3.0
3. Ricostruisce il LR scheduler pulito (CosineAnnealingLR) per le restanti 85 epoche
4. Ricrea il GradScaler se in fp16 (evita stati sporchi)
```

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric",
  "process_res": 770,
  "crop_size": 672,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "freeze_backbone_epochs": 15,
  "freeze_backbone_finetune_lr_ratio": 0.3,
  "batch_size": 16,
  "epochs": 100,
  "lr": 2e-05,
  "lr_head_multiplier": 3.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "silog_weight": 0.5,
  "silog_variance_focus": 0.85,
  "warmup_epochs": 2,
  "cosine_restart_period": 15,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 10,
  "resume": null
}
```

```log
Train Loss: 2.1384  MAE: 1.016  rmse: 2.231  s1: 0.680  delta1: 0.830
Val   Loss: 2.7790  MAE: 1.574  rmse: 2.635  s1: 0.362  delta1: 0.668
```

## struttura modello

```md
Struttura del modello (da3metric-large-ndsm):
Componente	                    Parametri	        %
Backbone (DinoV2 ViT-L)	        304,367,616	      91.1%
Head (DPT)	                    29,766,849	      8.9%
Totale	                        334,134,465	      100%
```

## 20260513_130622_tl

### Note
* immagine 1024

* sempre 100 con early stopping (15) in tl

* in tl carico tutto e in ft tolgo la head
* solo save model no checkpoint

* se sono tanti i pesi della head meglio non resettare

* scopri quali modelli non hanno i weights

* -3 se è da inizializzare, -4 se ci sono gia
* se overfitta scali di una unita di misura

* appena il modello viene caricato quali pesi vengono caricati e quanti parametri sono

### TL

transfer learning 100 epoche con 15 di early stopping, backbone freezata, augmentations base (no crop), immagini a 1024

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric/tl",
  "process_res": 1024,
  "crop_size": null,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": true,
  "early_stop_patience": 15,
  "save_weights_only": true,
  "batch_size": 16,
  "epochs": 100,
  "lr": 0.0001,
  "lr_head_multiplier": 1.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "warmup_epochs": 0,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 5,
  "resume": null
}
```

```log
Train Loss: 1.8954  MAE: 0.902  rmse: 2.090  s1: 0.449  delta1: 0.672
Val   Loss: 2.3179  MAE: 1.303  rmse: 2.579  s1: 0.207  delta1: 0.411
```

## 20260513_213725_ft

fine tuning come sopra 100 es 15

```json
{
  "data_root": "/data/waste/volume-estimation/dfc19",
  "output_dir": "/data/waste/volume-estimation/output/da3metric/ft",
  "process_res": 1024,
  "crop_size": null,
  "num_workers": 4,
  "model_name": "da3metric-large-ndsm",
  "max_depth": 80.0,
  "freeze_backbone": false,
  "early_stop_patience": 15,
  "save_weights_only": false,
  "batch_size": 10,
  "epochs": 100,
  "lr": 1e-05,
  "lr_head_multiplier": 1.0,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "amp": true,
  "loss": "l1grad",
  "grad_weight": 0.25,
  "grad_scales": 4,
  "warmup_epochs": 0,
  "log_interval": 50,
  "log_img_interval": 200,
  "val_interval": 1,
  "save_interval": 5,
  "resume": "/data/waste/volume-estimation/output/da3metric/tl/best_weights.pth"
}
```

```log
Train Loss: 1.4649  MAE: 0.585  rmse: 1.484  s1: 0.633  delta1: 0.790
Val   Loss: 1.8700  MAE: 0.910  rmse: 2.003  s1: 0.431  delta1: 0.672
```

### Worst predictions

```log
[*] Top 20 worst predictions (by MAE):
Rank   Name                 MAE      rmse     s1       d1       pred_min  pred_max  gt_min    gt_max   
----------------------------------------------------------------------------------------------------
1      JAX_167_018          3.636    4.619    0.0211   0.1428   1.32      73.64     0.00      80.00    
2      JAX_179_001          3.433    8.963    0.0132   0.0340   0.22      44.66     0.00      78.12    
3      JAX_359_002          2.967    4.834    0.1478   0.3116   0.36      20.24     0.00      35.03    
4      JAX_359_001          2.962    4.860    0.1438   0.3105   0.25      22.47     0.00      35.00    
5      JAX_559_001          2.865    4.737    0.1351   0.2908   0.08      27.81     0.00      33.21    
6      JAX_314_001          2.729    4.281    0.1296   0.2919   0.12      20.99     0.00      80.00    
7      JAX_164_012          2.710    4.637    0.0786   0.2212   0.20      58.33     0.00      79.99    
8      JAX_505_010          2.663    4.535    0.3580   0.5669   1.34      27.76     0.00      36.22    
9      JAX_505_026          2.611    4.555    0.1875   0.4857   0.86      31.10     0.00      35.79    
10     JAX_144_010          2.470    3.883    0.0968   0.2185   0.34      24.24     0.00      29.98    
11     JAX_359_015          2.447    4.137    0.1349   0.2859   0.41      24.10     0.00      34.96    
12     JAX_559_020          2.443    4.338    0.1628   0.3459   0.14      26.62     0.00      34.83    
13     JAX_359_006          2.425    4.065    0.2352   0.4728   0.56      23.84     0.00      35.42    
14     JAX_412_002          2.369    3.954    0.1522   0.3680   0.13      20.61     0.00      30.87    
15     JAX_559_012          2.356    4.132    0.1619   0.3346   0.07      26.25     0.00      33.20    
16     JAX_164_009          2.351    3.959    0.1233   0.2436   0.36      60.80     0.00      80.00    
17     JAX_276_001          2.349    3.953    0.1353   0.2967   0.13      21.51     0.00      29.88    
18     OMA_357_012          2.331    3.360    0.1518   0.3563   0.45      16.20     0.00      25.37    
19     JAX_559_022          2.289    4.050    0.1793   0.3648   0.06      26.65     0.00      33.21    
20     JAX_505_019          2.285    4.201    0.4391   0.6284   1.14      26.33     0.00      36.32
```

### Error distribution

```log
[*] Global per-image statistics (mean ± std):
         MAE: 0.9138 ± 0.5956
        rmse: 1.9199 ± 0.9643
          s1: 0.4314 ± 0.2053
      delta1: 0.6714 ± 0.1963

[*] Distribution of 694 images across thresholds:

--- MAE   (lower is better) ---
   Threshold   Count     Ratio
  --------------------------
       0.500     174   25.07%
       1.000     451   64.99%
       1.500     585   84.29%
       2.000     642   92.51%
       2.500     685   98.70%
       3.000     692   99.71%
       4.000     694  100.00%
       5.000     694  100.00%
       7.000     694  100.00%
      10.000     694  100.00%

--- rmse  (lower is better) ---
   Threshold   Count     Ratio
  --------------------------
       0.500      26    3.75%
       1.000      83   11.96%
       1.500     260   37.46%
       2.000     430   61.96%
       2.500     527   75.94%
       3.000     595   85.73%
       4.000     675   97.26%
       5.000     693   99.86%
       7.000     693   99.86%
      10.000     694  100.00%
      15.000     694  100.00%

--- s1    (% within 1.1  — higher better) ---
   Threshold   Count     Ratio
  --------------------------
       0.300     482   69.45%
       0.400     368   53.03%
       0.500     290   41.79%
       0.600     169   24.35%
       0.700      78   11.24%
       0.750      30    4.32%
       0.800      11    1.59%
       0.850       6    0.86%
       0.900       2    0.29%
       0.950       2    0.29%

--- delta1 (% within 1.25 — higher better) ---
   Threshold   Count     Ratio
  --------------------------
       0.300     652   93.95%
       0.400     599   86.31%
       0.500     556   80.12%
       0.600     493   71.04%
       0.700     399   57.49%
       0.750     314   45.24%
       0.800     213   30.69%
       0.850     104   14.99%
       0.900      30    4.32%
       0.950       6    0.86%
```

## prossimi passi

valutare il dafh (anche se marginale forse)

due geojson, nel primo sia droni che satellite (match drone satellite)
secondo ha dati su monocular satellite
sensor type ci dice se è drone o satellite
ce n'è un terzo con i dati nuovi che ci hanno mandato

geojson viewer
obiettivo è capire quali dati hanno la coppia (e estrarre metadata)
la coppia deve essere satellite drone e stesso periodo
con area sappiamo quante immagini possiamo ottenere

slide con mafenet che non funziona (loss ecc) e da3 che invece va

shapely, geopandas (librerie per python)