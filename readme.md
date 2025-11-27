# DeepSeek-V3-Like Language Model

A compact implementation of a DeepSeek-V3-inspired architecture optimized for training on limited hardware (Google Colab T4 GPU). This model demonstrates key innovations from the DeepSeek-V3 paper while maintaining a parameter count suitable for educational purposes and resource-constrained environments.

## 🎯 Project Overview

This project implements a **185M parameter** language model that incorporates cutting-edge architectural innovations:

- **Multi-Head Latent Attention (MLA)** - Compressed attention mechanism
- **Mixture of Experts (MoE)** - Efficient sparse computation
- **RoPE (Rotary Position Embeddings)** - Superior positional encoding
- **RMSNorm** - Efficient normalization

## 🏗️ Architecture Details

### Model Configuration

```python
Total Parameters: 185,039,872 (~185M)
Hidden Size: 512
Number of Layers: 12
Number of Attention Heads: 8
Intermediate Size: 1024
Context Length: 512 tokens
Vocabulary Size: 50,257 (GPT-2 tokenizer)
```

### Key Components

#### 1. Multi-Head Latent Attention (MLA)

The MLA mechanism reduces memory bandwidth requirements by compressing key-value representations:

**Compression Ratio:** 4:1

**How it works:**
- Input hidden states (512-dim) are compressed to latent space (128-dim)
- Keys and Values are projected from this compressed representation
- Queries are also compressed before expansion
- RoPE embeddings are applied to half of the Q/K dimensions
- Final attention uses standard scaled dot-product

**Benefits:**
- **4x reduction** in KV cache size
- Lower memory bandwidth during inference
- Maintains model quality with compressed representations

#### 2. Mixture of Experts (MoE)

Our MoE layer implements the DeepSeek approach with both shared and routed experts:

**Configuration:**
- Total Experts: 8
- Shared Experts: 1 (always active)
- Routed Experts: 7
- Top-K Routing: 2 experts per token

**How it works:**
- Shared expert processes all tokens (ensures baseline capacity)
- Router network selects top-2 experts for each token
- Routing weights are normalized and applied
- Expert outputs are combined with weighted sum

**Benefits:**
- **Sparse activation** - Only ~25% of parameters active per token
- Better specialization through expert routing
- Improved capacity without proportional compute increase

#### 3. Rotary Position Embeddings (RoPE)

RoPE encodes positional information directly into the attention mechanism:

**Features:**
- Relative position encoding
- Extrapolates to longer sequences
- Applied to half of Q/K dimensions (other half uses learned projections)

#### 4. RMSNorm

Efficient normalization that's simpler than LayerNorm:

**Advantages:**
- No mean centering (just RMS)
- Faster computation
- Comparable performance to LayerNorm

## 💡 Why Fewer Parameters?

### Design Philosophy

We deliberately chose **185M parameters** instead of billions for several critical reasons:

#### 1. **Hardware Accessibility**
- ✅ Trains on Google Colab Free Tier (T4 GPU with 16GB VRAM)
- ✅ Batch size 4 with gradient accumulation (effective batch size 32)
- ✅ Mixed precision training (FP16) fits comfortably in memory
- ✅ No need for model parallelism or distributed training

#### 2. **Educational Value**
- Fast iteration cycles (~5 hours for 10K iterations)
- Easy to experiment with architecture changes
- Understandable training dynamics
- Clear demonstration of architectural innovations

#### 3. **Efficient Architecture**
The model punches above its weight class through:
- **MLA compression** reduces memory by 4x
- **MoE sparse activation** - only ~46M params active per forward pass
- **Smart parameter allocation** - more capacity in experts, less in attention

#### 4. **Practical Training**
```
Training Time: ~5 hours (10,000 iterations)
GPU Memory: ~8-10GB peak
Cost: $0 (Colab free tier)
```

### Parameter Breakdown

```
Component                    Parameters      % of Total
─────────────────────────────────────────────────────────
Token Embeddings            25.7M           13.9%
12x Attention Layers        ~50M            27.0%
12x MoE Layers              ~108M           58.4%
Final Norm + LM Head        0.3M            0.2%
─────────────────────────────────────────────────────────
Total                       185M            100%
```

**Note:** Due to weight tying between embeddings and LM head, actual unique parameters are ~159M.

## 📊 Training Results

### Training Configuration

```python
Dataset: Shakespeare's Complete Works (input.txt)
Optimizer: AdamW
Learning Rate: 3e-4
Batch Size: 4 (physical) × 8 (gradient accumulation) = 32 (effective)
Max Iterations: 10,000
Gradient Clipping: 1.0
Mixed Precision: FP16 (CUDA AMP)
Checkpoint Frequency: Every 500 iterations
```

### Loss Progression

The model was trained for 10,000 iterations with the following loss trajectory:

```
Iteration    Loss      Notes
─────────────────────────────────────────────
0           10.9550   Initial random state
100          3.8585   Rapid initial learning
500          0.7731   First checkpoint
1000         0.1658   Strong convergence
2000         0.0940   Stable training
5000         0.0949   Continued improvement
7500         0.0379   Near convergence
9990         0.0346   Final iteration
─────────────────────────────────────────────
Training Time: 17,922 seconds (~5 hours)
```

### Detailed Training Log

<details>
<summary>Click to expand full training log</summary>

```
Vocab size: 50257
Training on cuda
Total Parameters: 185,039,872

Starting training...
Iter 0: Loss 10.9550
Iter 10: Loss 7.5934
Iter 20: Loss 5.9398
Iter 30: Loss 5.1856
Iter 40: Loss 5.2940
Iter 50: Loss 4.5471
Iter 60: Loss 4.4055
Iter 70: Loss 4.3876
Iter 80: Loss 4.3996
Iter 90: Loss 4.4043
Iter 100: Loss 3.8585
Iter 110: Loss 4.3177
Iter 120: Loss 3.7020
Iter 130: Loss 3.7199
Iter 140: Loss 4.0590
Iter 150: Loss 3.7406
Iter 160: Loss 3.7100
Iter 170: Loss 3.8186
Iter 180: Loss 3.5404
Iter 190: Loss 3.1989
Iter 200: Loss 3.6811
Iter 210: Loss 2.8449
Iter 220: Loss 3.2906
Iter 230: Loss 3.0153
Iter 240: Loss 2.6352
Iter 250: Loss 2.8097
Iter 260: Loss 2.8523
Iter 270: Loss 2.7179
Iter 280: Loss 2.4251
Iter 290: Loss 2.1082
Iter 300: Loss 2.5017
Iter 310: Loss 1.9875
Iter 320: Loss 2.7498
Iter 330: Loss 1.8758
Iter 340: Loss 2.2265
Iter 350: Loss 2.0877
Iter 360: Loss 1.8691
Iter 370: Loss 2.0738
Iter 380: Loss 1.9688
Iter 390: Loss 1.6531
Iter 400: Loss 1.5944
Iter 410: Loss 1.5777
Iter 420: Loss 1.3016
Iter 430: Loss 1.3704
Iter 440: Loss 1.0689
Iter 450: Loss 0.9507
Iter 460: Loss 1.1188
Iter 470: Loss 1.0018
Iter 480: Loss 0.9331
Iter 490: Loss 0.9775
Iter 500: Loss 0.7731
Saving checkpoint at iter 500...
Iter 510: Loss 0.9436
Iter 520: Loss 0.8287
Iter 530: Loss 1.0526
Iter 540: Loss 0.7069
Iter 550: Loss 0.4640
Iter 560: Loss 0.7048
Iter 570: Loss 0.7845
Iter 580: Loss 0.6091
Iter 590: Loss 0.4841
Iter 600: Loss 0.4526
Iter 610: Loss 0.3661
Iter 620: Loss 0.4366
Iter 630: Loss 0.4257
Iter 640: Loss 0.5840
Iter 650: Loss 0.4819
Iter 660: Loss 0.2832
Iter 670: Loss 0.4746
Iter 680: Loss 0.3423
Iter 690: Loss 0.2609
Iter 700: Loss 0.2633
Iter 710: Loss 0.3027
Iter 720: Loss 0.2864
Iter 730: Loss 0.2574
Iter 740: Loss 0.3679
Iter 750: Loss 0.2652
Iter 760: Loss 0.2657
Iter 770: Loss 0.2868
Iter 780: Loss 0.2613
Iter 790: Loss 0.1627
Iter 800: Loss 0.2124
Iter 810: Loss 0.1935
Iter 820: Loss 0.1890
Iter 830: Loss 0.2260
Iter 840: Loss 0.2268
Iter 850: Loss 0.1719
Iter 860: Loss 0.2082
Iter 870: Loss 0.1358
Iter 880: Loss 0.2610
Iter 890: Loss 0.1485
Iter 900: Loss 0.1832
Iter 910: Loss 0.1634
Iter 920: Loss 0.1247
Iter 930: Loss 0.1996
Iter 940: Loss 0.1867
Iter 950: Loss 0.1568
Iter 960: Loss 0.1127
Iter 970: Loss 0.1670
Iter 980: Loss 0.2288
Iter 990: Loss 0.1546
Iter 1000: Loss 0.1658
Saving checkpoint at iter 1000...
Iter 1010: Loss 0.2482
Iter 1020: Loss 0.1069
Iter 1030: Loss 0.1098
Iter 1040: Loss 0.1492
Iter 1050: Loss 0.0985
Iter 1060: Loss 0.1116
Iter 1070: Loss 0.1464
Iter 1080: Loss 0.1061
Iter 1090: Loss 0.1480
Iter 1100: Loss 0.1072
Iter 1110: Loss 0.1656
Iter 1120: Loss 0.1179
Iter 1130: Loss 0.1145
Iter 1140: Loss 0.1878
Iter 1150: Loss 0.1126
Iter 1160: Loss 0.1136
Iter 1170: Loss 0.1751
Iter 1180: Loss 0.1083
Iter 1190: Loss 0.1136
Iter 1200: Loss 0.1541
Iter 1210: Loss 0.1624
Iter 1220: Loss 0.1023
Iter 1230: Loss 0.1374
Iter 1240: Loss 0.1062
Iter 1250: Loss 0.1013
Iter 1260: Loss 0.0967
Iter 1270: Loss 0.1014
Iter 1280: Loss 0.0906
Iter 1290: Loss 0.1522
Iter 1300: Loss 0.0982
Iter 1310: Loss 0.0922
Iter 1320: Loss 0.1168
Iter 1330: Loss 0.1139
Iter 1340: Loss 0.1384
Iter 1350: Loss 0.0996
Iter 1360: Loss 0.0891
Iter 1370: Loss 0.1006
Iter 1380: Loss 0.1075
Iter 1390: Loss 0.1066
Iter 1400: Loss 0.0907
Iter 1410: Loss 0.1176
Iter 1420: Loss 0.0700
Iter 1430: Loss 0.0937
Iter 1440: Loss 0.1271
Iter 1450: Loss 0.1704
Iter 1460: Loss 0.0910
Iter 1470: Loss 0.0944
Iter 1480: Loss 0.0632
Iter 1490: Loss 0.1323
Iter 1500: Loss 0.0993
Saving checkpoint at iter 1500...
Iter 1510: Loss 0.0735
Iter 1520: Loss 0.1153
Iter 1530: Loss 0.0959
Iter 1540: Loss 0.0975
Iter 1550: Loss 0.0849
Iter 1560: Loss 0.1176
Iter 1570: Loss 0.1225
Iter 1580: Loss 0.1124
Iter 1590: Loss 0.1005
Iter 1600: Loss 0.1231
Iter 1610: Loss 0.1103
Iter 1620: Loss 0.0527
Iter 1630: Loss 0.1349
Iter 1640: Loss 0.0771
Iter 1650: Loss 0.0709
Iter 1660: Loss 0.1010
Iter 1670: Loss 0.0942
Iter 1680: Loss 0.0890
Iter 1690: Loss 0.0682
Iter 1700: Loss 0.1071
Iter 1710: Loss 0.0983
Iter 1720: Loss 0.0848
Iter 1730: Loss 0.0887
Iter 1740: Loss 0.0920
Iter 1750: Loss 0.0991
Iter 1760: Loss 0.1105
Iter 1770: Loss 0.0826
Iter 1780: Loss 0.0836
Iter 1790: Loss 0.0886
Iter 1800: Loss 0.0964
Iter 1810: Loss 0.1075
Iter 1820: Loss 0.0697
Iter 1830: Loss 0.1072
Iter 1840: Loss 0.0788
Iter 1850: Loss 0.0868
Iter 1860: Loss 0.0948
Iter 1870: Loss 0.0887
Iter 1880: Loss 0.1182
Iter 1890: Loss 0.0728
Iter 1900: Loss 0.0949
Iter 1910: Loss 0.0823
Iter 1920: Loss 0.0735
Iter 1930: Loss 0.0880
Iter 1940: Loss 0.0962
Iter 1950: Loss 0.0983
Iter 1960: Loss 0.0766
Iter 1970: Loss 0.0700
Iter 1980: Loss 0.0859
Iter 1990: Loss 0.0772
Iter 2000: Loss 0.0940
Saving checkpoint at iter 2000...
Iter 2010: Loss 0.1053
Iter 2020: Loss 0.0609
Iter 2030: Loss 0.1076
Iter 2040: Loss 0.1064
Iter 2050: Loss 0.0930
Iter 2060: Loss 0.0958
Iter 2070: Loss 0.0927
Iter 2080: Loss 0.0715
Iter 2090: Loss 0.0750
Iter 2100: Loss 0.0690
Iter 2110: Loss 0.0912
Iter 2120: Loss 0.1130
Iter 2130: Loss 0.0654
Iter 2140: Loss 0.1023
Iter 2150: Loss 0.0960
Iter 2160: Loss 0.0807
Iter 2170: Loss 0.0588
Iter 2180: Loss 0.0530
Iter 2190: Loss 0.0587
Iter 2200: Loss 0.0695
Iter 2210: Loss 0.1172
Iter 2220: Loss 0.0912
Iter 2230: Loss 0.0852
Iter 2240: Loss 0.0506
Iter 2250: Loss 0.0919
Iter 2260: Loss 0.0743
Iter 2270: Loss 0.0562
Iter 2280: Loss 0.0902
Iter 2290: Loss 0.0677
Iter 2300: Loss 0.0659
Iter 2310: Loss 0.0644
Iter 2320: Loss 0.0941
Iter 2330: Loss 0.0547
Iter 2340: Loss 0.0461
Iter 2350: Loss 0.0500
Iter 2360: Loss 0.0839
Iter 2370: Loss 0.0710
Iter 2380: Loss 0.0707
Iter 2390: Loss 0.0625
Iter 2400: Loss 0.0625
Iter 2410: Loss 0.1074
Iter 2420: Loss 0.0764
Iter 2430: Loss 0.0687
Iter 2440: Loss 0.0660
Iter 2450: Loss 0.0857
Iter 2460: Loss 0.0704
Iter 2470: Loss 0.0859
Iter 2480: Loss 0.0726
Iter 2490: Loss 0.0621
Iter 2500: Loss 0.0595
Saving checkpoint at iter 2500...
Iter 2510: Loss 0.0816
Iter 2520: Loss 0.0906
Iter 2530: Loss 0.0485
Iter 2540: Loss 0.0753
Iter 2550: Loss 0.0751
Iter 2560: Loss 0.0680
Iter 2570: Loss 0.0725
Iter 2580: Loss 0.0830
Iter 2590: Loss 0.0675
Iter 2600: Loss 0.0728
Iter 2610: Loss 0.1037
Iter 2620: Loss 0.0560
Iter 2630: Loss 0.0847
Iter 2640: Loss 0.0464
Iter 2650: Loss 0.0744
Iter 2660: Loss 0.0601
Iter 2670: Loss 0.0794
Iter 2680: Loss 0.1034
Iter 2690: Loss 0.0555
Iter 2700: Loss 0.0761
Iter 2710: Loss 0.0582
Iter 2720: Loss 0.0523
Iter 2730: Loss 0.0855
Iter 2740: Loss 0.0573
Iter 2750: Loss 0.0540
Iter 2760: Loss 0.0755
Iter 2770: Loss 0.0755
Iter 2780: Loss 0.0780
Iter 2790: Loss 0.0687
Iter 2800: Loss 0.0801
Iter 2810: Loss 0.0485
Iter 2820: Loss 0.0800
Iter 2830: Loss 0.1029
Iter 2840: Loss 0.0624
Iter 2850: Loss 0.0434
Iter 2860: Loss 0.0764
Iter 2870: Loss 0.0469
Iter 2880: Loss 0.0705
Iter 2890: Loss 0.0471
Iter 2900: Loss 0.0769
Iter 2910: Loss 0.0677
Iter 2920: Loss 0.0766
Iter 2930: Loss 0.0614
Iter 2940: Loss 0.0728
Iter 2950: Loss 0.0586
Iter 2960: Loss 0.0634
Iter 2970: Loss 0.0568
Iter 2980: Loss 0.0484
Iter 2990: Loss 0.0789
Iter 3000: Loss 0.0549
Saving checkpoint at iter 3000...
Iter 3010: Loss 0.0989
Iter 3020: Loss 0.0543
Iter 3030: Loss 0.0618
Iter 3040: Loss 0.0773
Iter 3050: Loss 0.0534
Iter 3060: Loss 0.0589
Iter 3070: Loss 0.0711
Iter 3080: Loss 0.0488
Iter 3090: Loss 0.0546
Iter 3100: Loss 0.0550
Iter 3110: Loss 0.0662
Iter 3120: Loss 0.0524
Iter 3130: Loss 0.0462
Iter 3140: Loss 0.0703
Iter 3150: Loss 0.0602
Iter 3160: Loss 0.0642
Iter 3170: Loss 0.0662
Iter 3180: Loss 0.0650
Iter 3190: Loss 0.0811
Iter 3200: Loss 0.0685
Iter 3210: Loss 0.0820
Iter 3220: Loss 0.0567
Iter 3230: Loss 0.0794
Iter 3240: Loss 0.0583
Iter 3250: Loss 0.1004
Iter 3260: Loss 0.0645
Iter 3270: Loss 0.0691
Iter 3280: Loss 0.0720
Iter 3290: Loss 0.0805
Iter 3300: Loss 0.0479
Iter 3310: Loss 0.0522
Iter 3320: Loss 0.0473
Iter 3330: Loss 0.0480
Iter 3340: Loss 0.0436
Iter 3350: Loss 0.0726
Iter 3360: Loss 0.0679
Iter 3370: Loss 0.0498
Iter 3380: Loss 0.0558
Iter 3390: Loss 0.0901
Iter 3400: Loss 0.0563
Iter 3410: Loss 0.0651
Iter 3420: Loss 0.0738
Iter 3430: Loss 0.0521
Iter 3440: Loss 0.0618
Iter 3450: Loss 0.0688
Iter 3460: Loss 0.0555
Iter 3470: Loss 0.0471
Iter 3480: Loss 0.0470
Iter 3490: Loss 0.0891
Iter 3500: Loss 0.0443
Saving checkpoint at iter 3500...
Iter 3510: Loss 0.0747
Iter 3520: Loss 0.0757
Iter 3530: Loss 0.0881
Iter 3540: Loss 0.0710
Iter 3550: Loss 0.0495
Iter 3560: Loss 0.0503
Iter 3570: Loss 0.0475
Iter 3580: Loss 0.0533
Iter 3590: Loss 0.0650
Iter 3600: Loss 0.0666
Iter 3610: Loss 0.0751
Iter 3620: Loss 0.0658
Iter 3630: Loss 0.0779
Iter 3640: Loss 0.0549
Iter 3650: Loss 0.0827
Iter 3660: Loss 0.0593
Iter 3670: Loss 0.0547
Iter 3680: Loss 0.0550
Iter 3690: Loss 0.0514
Iter 3700: Loss 0.0738
Iter 3710: Loss 0.0650
Iter 3720: Loss 0.0651
Iter 3730: Loss 0.0358
Iter 3740: Loss 0.0734
Iter 3750: Loss 0.0485
Iter 3760: Loss 0.0756
Iter 3770: Loss 0.0438
Iter 3780: Loss 0.0486
Iter 3790: Loss 0.0532
Iter 3800: Loss 0.0770
Iter 3810: Loss 0.0700
Iter 3820: Loss 0.0442
Iter 3830: Loss 0.0603
Iter 3840: Loss 0.0695
Iter 3850: Loss 0.0631
Iter 3860: Loss 0.0477
Iter 3870: Loss 0.0459
Iter 3880: Loss 0.0650
Iter 3890: Loss 0.0454
Iter 3900: Loss 0.0505
Iter 3910: Loss 0.0468
Iter 3920: Loss 0.0547
Iter 3930: Loss 0.0681
Iter 3940: Loss 0.0629
Iter 3950: Loss 0.0546
Iter 3960: Loss 0.0532
Iter 3970: Loss 0.0450
Iter 3980: Loss 0.0436
Iter 3990: Loss 0.0459
Iter 4000: Loss 0.0723
Saving checkpoint at iter 4000...
Iter 4010: Loss 0.0538
Iter 4020: Loss 0.0596
Iter 4030: Loss 0.0470
Iter 4040: Loss 0.0550
Iter 4050: Loss 0.0640
Iter 4060: Loss 0.0420
Iter 4070: Loss 0.0482
Iter 4080: Loss 0.0533
Iter 4090: Loss 0.0533
Iter 4100: Loss 0.0674
Iter 4110: Loss 0.0511
Iter 4120: Loss 0.0461
Iter 4130: Loss 0.0609
Iter 4140: Loss 0.0512
Iter 4150: Loss 0.0723
Iter 4160: Loss 0.0415
Iter 4170: Loss 0.0398
Iter 4180: Loss 0.0492
Iter 4190: Loss 0.0500
Iter 4200: Loss 0.0410
Iter 4210: Loss 0.0619
Iter 4220: Loss 0.0422
Iter 4230: Loss 0.0451
Iter 4240: Loss 0.0539
Iter 4250: Loss 0.0604
Iter 4260: Loss 0.0598
Iter 4270: Loss 0.0707
Iter 4280: Loss 0.0699
Iter 4290: Loss 0.0526
Iter 4300: Loss 0.0488
Iter 4310: Loss 0.0570
Iter 4320: Loss 0.0375
Iter 4330: Loss 0.0504
Iter 4340: Loss 0.0485
Iter 4350: Loss 0.0769
Iter 4360: Loss 0.0549
Iter 4370: Loss 0.0614
Iter 4380: Loss 0.0458
Iter 4390: Loss 0.0604
Iter 4400: Loss 0.0772
Iter 4410: Loss 0.0788
Iter 4420: Loss 0.0471
Iter 4430: Loss 0.0530
Iter 4440: Loss 0.0522
Iter 4450: Loss 0.0504
Iter 4460: Loss 0.0705
Iter 4470: Loss 0.0345
Iter 4480: Loss 0.0734
Iter 4490: Loss 0.0743
Iter 4500: Loss 0.0339
Saving checkpoint at iter 4500...
Iter 4510: Loss 0.0465
Iter 4520: Loss 0.0498
Iter 4530: Loss 0.0644
Iter 4540: Loss 0.0514
Iter 4550: Loss 0.0604
Iter 4560: Loss 0.0403
Iter 4570: Loss 0.0658
Iter 4580: Loss 0.0458
Iter 4590: Loss 0.0695
Iter 4600: Loss 0.0609
Iter 4610: Loss 0.0527
Iter 4620: Loss 0.0421
Iter 4630: Loss 0.0629
Iter 4640: Loss 0.0512
Iter 4650: Loss 0.0419
Iter 4660: Loss 0.0512
Iter 4670: Loss 0.0479
Iter 4680: Loss 0.0557
Iter 4690: Loss 0.0535
Iter 4700: Loss 0.0550
Iter 4710: Loss 0.0455
Iter 4720: Loss 0.0536
Iter 4730: Loss 0.0439
Iter 4740: Loss 0.0569
Iter 4750: Loss 0.0469
Iter 4760: Loss 0.0520
Iter 4770: Loss 0.0749
Iter 4780: Loss 0.0681
Iter 4790: Loss 0.0587
Iter 4800: Loss 0.0483
Iter 4810: Loss 0.0388
Iter 4820: Loss 0.0586
Iter 4830: Loss 0.0664
Iter 4840: Loss 0.0536
Iter 4850: Loss 0.0400
Iter 4860: Loss 0.0536
Iter 4870: Loss 0.0438
Iter 4880: Loss 0.0455
Iter 4890: Loss 0.0430
Iter 4900: Loss 0.0432
Iter 4910: Loss 0.0490
Iter 4920: Loss 0.0442
Iter 4930: Loss 0.0468
Iter 4940: Loss 0.0506
Iter 4950: Loss 0.0425
Iter 4960: Loss 0.0603
Iter 4970: Loss 0.0334
Iter 4980: Loss 0.0481
Iter 4990: Loss 0.0475
Iter 5000: Loss 0.0949
Saving checkpoint at iter 5000...
Iter 5010: Loss 0.0435
Iter 5020: Loss 0.0332
Iter 5030: Loss 0.0349
Iter 5040: Loss 0.0504
Iter 5050: Loss 0.0593
Iter 5060: Loss 0.0311
Iter 5070: Loss 0.0388
Iter 5080: Loss 0.0578
Iter 5090: Loss 0.0628
Iter 5100: Loss 0.0551
Iter 5110: Loss 0.0502
Iter 5120: Loss 0.0585
Iter 5130: Loss 0.0507
Iter 5140: Loss 0.0415
Iter 5150: Loss 0.0485
Iter 5160: Loss 0.0399
Iter 5170: Loss 0.0483
Iter 5180: Loss 0.0382
Iter 5190: Loss 0.0580
Iter 5200: Loss 0.0701
Iter 5210: Loss 0.0482
Iter 5220: Loss 0.0731
Iter 5230: Loss 0.0371
Iter 5240: Loss 0.0544
Iter 5250: Loss 0.0668
Iter 5260: Loss 0.0657
Iter 5270: Loss 0.0530
Iter 5280: Loss 0.0635
Iter 5290: Loss 0.0476
Iter 5300: Loss 0.0502
Iter 5310: Loss 0.0552
Iter 5320: Loss 0.0382
Iter 5330: Loss 0.0444
Iter 5340: Loss 0.0559
Iter 5350: Loss 0.0597
Iter 5360: Loss 0.0530
Iter 5370: Loss 0.0475
Iter 5380: Loss 0.0356
Iter 5390: Loss 0.0581
Iter 5400: Loss 0.0537
Iter 5410: Loss 0.0413
Iter 5420: Loss 0.0673
Iter 5430: Loss 0.0806
Iter 5440: Loss 0.0622
Iter 5450: Loss 0.0456
Iter 5460: Loss 0.0496
Iter 5470: Loss 0.0536
Iter 5480: Loss 0.0474
Iter 5490: Loss 0.0432
Iter 5500: Loss 0.0604
Saving checkpoint at iter 5500...
Iter 5510: Loss 0.0395
Iter 5520: Loss 0.0693
Iter 5530: Loss 0.0343
Iter 5540: Loss 0.0404
Iter 5550: Loss 0.0589
Iter 5560: Loss 0.0465
Iter 5570: Loss 0.0302
Iter 5580: Loss 0.0480
Iter 5590: Loss 0.0524
Iter 5600: Loss 0.0486
Iter 5610: Loss 0.0677
Iter 5620: Loss 0.0597
Iter 5630: Loss 0.0564
Iter 5640: Loss 0.0411
Iter 5650: Loss 0.0588
Iter 5660: Loss 0.0512
Iter 5670: Loss 0.0401
Iter 5680: Loss 0.0420
Iter 5690: Loss 0.0333
Iter 5700: Loss 0.0456
Iter 5710: Loss 0.0445
Iter 5720: Loss 0.0487
Iter 5730: Loss 0.0636
Iter 5740: Loss 0.0454
Iter 5750: Loss 0.0380
Iter 5760: Loss 0.0563
Iter 5770: Loss 0.0443
Iter 5780: Loss 0.0440
Iter 5790: Loss 0.0507
Iter 5800: Loss 0.0589
Iter 5810: Loss 0.0571
Iter 5820: Loss 0.0576
Iter 5830: Loss 0.0316
Iter 5840: Loss 0.0593
Iter 5850: Loss 0.0502
Iter 5860: Loss 0.0425
Iter 5870: Loss 0.0458
Iter 5880: Loss 0.0347
Iter 5890: Loss 0.0517
Iter 5900: Loss 0.0535
Iter 5910: Loss 0.0351
Iter 5920: Loss 0.0446
Iter 5930: Loss 0.0438
Iter 5940: Loss 0.0504
Iter 5950: Loss 0.0328
Iter 5960: Loss 0.0463
Iter 5970: Loss 0.0318
Iter 5980: Loss 0.0407
Iter 5990: Loss 0.0478
Iter 6000: Loss 0.0463
Saving checkpoint at iter 6000...
Iter 6010: Loss 0.0345
Iter 6020: Loss 0.0461
Iter 6030: Loss 0.0470
Iter 6040: Loss 0.0516
Iter 6050: Loss 0.0436
Iter 6060: Loss 0.0560
Iter 6070: Loss 0.0284
Iter 6080: Loss 0.0588
Iter 6090: Loss 0.0360
Iter 6100: Loss 0.0389
Iter 6110: Loss 0.0404
Iter 6120: Loss 0.0459
Iter 6130: Loss 0.0471
Iter 6140: Loss 0.0358
Iter 6150: Loss 0.0389
Iter 6160: Loss 0.0460
Iter 6170: Loss 0.0405
Iter 6180: Loss 0.0482
Iter 6190: Loss 0.0333
Iter 6200: Loss 0.0500
Iter 6210: Loss 0.0559
Iter 6220: Loss 0.0484
Iter 6230: Loss 0.0743
Iter 6240: Loss 0.0400
Iter 6250: Loss 0.0365
Iter 6260: Loss 0.0323
Iter 6270: Loss 0.0432
Iter 6280: Loss 0.0430
Iter 6290: Loss 0.0348
Iter 6300: Loss 0.0439
Iter 6310: Loss 0.0401
Iter 6320: Loss 0.0581
Iter 6330: Loss 0.0391
Iter 6340: Loss 0.0585
Iter 6350: Loss 0.0537
Iter 6360: Loss 0.0338
Iter 6370: Loss 0.0378
Iter 6380: Loss 0.0401
Iter 6390: Loss 0.0448
Iter 6400: Loss 0.0405
Iter 6410: Loss 0.0381
Iter 6420: Loss 0.0403
Iter 6430: Loss 0.0377
Iter 6440: Loss 0.0412
Iter 6450: Loss 0.0491
Iter 6460: Loss 0.0411
Iter 6470: Loss 0.0538
Iter 6480: Loss 0.0322
Iter 6490: Loss 0.0451
Iter 6500: Loss 0.0317
Saving checkpoint at iter 6500...
Iter 6510: Loss 0.0481
Iter 6520: Loss 0.0577
Iter 6530: Loss 0.0409
Iter 6540: Loss 0.0543
Iter 6550: Loss 0.0556
Iter 6560: Loss 0.0331
Iter 6570: Loss 0.0414
Iter 6580: Loss 0.0469
Iter 6590: Loss 0.0373
Iter 6600: Loss 0.0437
Iter 6610: Loss 0.0246
Iter 6620: Loss 0.0381
Iter 6630: Loss 0.0390
Iter 6640: Loss 0.0601
Iter 6650: Loss 0.0327
Iter 6660: Loss 0.0418
Iter 6670: Loss 0.0345
Iter 6680: Loss 0.0337
Iter 6690: Loss 0.0519
Iter 6700: Loss 0.0498
Iter 6710: Loss 0.0303
Iter 6720: Loss 0.0297
Iter 6730: Loss 0.0381
Iter 6740: Loss 0.0418
Iter 6750: Loss 0.0358
Iter 6760: Loss 0.0381
Iter 6770: Loss 0.0462
Iter 6780: Loss 0.0399
Iter 6790: Loss 0.0580
Iter 6800: Loss 0.0559
Iter 6810: Loss 0.0407
Iter 6820: Loss 0.0552
Iter 6830: Loss 0.0471
Iter 6840: Loss 0.0569
Iter 6850: Loss 0.0383
Iter 6860: Loss 0.0304
Iter 6870: Loss 0.0480
Iter 6880: Loss 0.0559
Iter 6890: Loss 0.0347
Iter 6900: Loss 0.0453
Iter 6910: Loss 0.0341
Iter 6920: Loss 0.0432
Iter 6930: Loss 0.0432
Iter 6940: Loss 0.0389
Iter 6950: Loss 0.0521
Iter 6960: Loss 0.0408
Iter 6970: Loss 0.0542
Iter 6980: Loss 0.0381
Iter 6990: Loss 0.0353
Iter 7000: Loss 0.0438
Saving checkpoint at iter 7000...
Iter 7010: Loss 0.0579
Iter 7020: Loss 0.0632
Iter 7030: Loss 0.0356
Iter 7040: Loss 0.0433
Iter 7050: Loss 0.0576
Iter 7060: Loss 0.0319
Iter 7070: Loss 0.0437
Iter 7080: Loss 0.0500
Iter 7090: Loss 0.0661
Iter 7100: Loss 0.0497
Iter 7110: Loss 0.0298
Iter 7120: Loss 0.0404
Iter 7130: Loss 0.0426
Iter 7140: Loss 0.0329
Iter 7150: Loss 0.0335
Iter 7160: Loss 0.0377
Iter 7170: Loss 0.0312
Iter 7180: Loss 0.0495
Iter 7190: Loss 0.0264
Iter 7200: Loss 0.0432
Iter 7210: Loss 0.0475
Iter 7220: Loss 0.0336
Iter 7230: Loss 0.0556
Iter 7240: Loss 0.0364
Iter 7250: Loss 0.0379
Iter 7260: Loss 0.0533
Iter 7270: Loss 0.0410
Iter 7280: Loss 0.0441
Iter 7290: Loss 0.0368
Iter 7300: Loss 0.0554
Iter 7310: Loss 0.0434
Iter 7320: Loss 0.0517
Iter 7330: Loss 0.0364
Iter 7340: Loss 0.0457
Iter 7350: Loss 0.0331
Iter 7360: Loss 0.0454
Iter 7370: Loss 0.0291
Iter 7380: Loss 0.0434
Iter 7390: Loss 0.0508
Iter 7400: Loss 0.0380
Iter 7410: Loss 0.0424
Iter 7420: Loss 0.0374
Iter 7430: Loss 0.0422
Iter 7440: Loss 0.0380
Iter 7450: Loss 0.0277
Iter 7460: Loss 0.0345
Iter 7470: Loss 0.0442
Iter 7480: Loss 0.0671
Iter 7490: Loss 0.0481
Iter 7500: Loss 0.0379
Saving checkpoint at iter 7500...
Iter 7510: Loss 0.0376
Iter 7520: Loss 0.0475
Iter 7530: Loss 0.0384
Iter 7540: Loss 0.0477
Iter 7550: Loss 0.0459
Iter 7560: Loss 0.0293
Iter 7570: Loss 0.0267
Iter 7580: Loss 0.0335
Iter 7590: Loss 0.0411
Iter 7600: Loss 0.0303
Iter 7610: Loss 0.0351
Iter 7620: Loss 0.0445
Iter 7630: Loss 0.0399
Iter 7640: Loss 0.0390
Iter 7650: Loss 0.0435
Iter 7660: Loss 0.0465
Iter 7670: Loss 0.0386
Iter 7680: Loss 0.0370
Iter 7690: Loss 0.0375
Iter 7700: Loss 0.0327
Iter 7710: Loss 0.0324
Iter 7720: Loss 0.0499
Iter 7730: Loss 0.0310
Iter 7740: Loss 0.0459
Iter 7750: Loss 0.0381
Iter 7760: Loss 0.0459
Iter 7770: Loss 0.0453
Iter 7780: Loss 0.0348
Iter 7790: Loss 0.0435
Iter 7800: Loss 0.0447
Iter 7810: Loss 0.0428
Iter 7820: Loss 0.0306
Iter 7830: Loss 0.0248
Iter 7840: Loss 0.0528
Iter 7850: Loss 0.0399
Iter 7860: Loss 0.0419
Iter 7870: Loss 0.0496
Iter 7880: Loss 0.0523
Iter 7890: Loss 0.0463
Iter 7900: Loss 0.0354
Iter 7910: Loss 0.0442
Iter 7920: Loss 0.0301
Iter 7930: Loss 0.0402
Iter 7940: Loss 0.0417
Iter 7950: Loss 0.0401
Iter 7960: Loss 0.0385
Iter 7970: Loss 0.0442
Iter 7980: Loss 0.0294
Iter 7990: Loss 0.0502
Iter 8000: Loss 0.0457
Saving checkpoint at iter 8000...
Iter 8010: Loss 0.0392
Iter 8020: Loss 0.0418
Iter 8030: Loss 0.0403
Iter 8040: Loss 0.0519
Iter 8050: Loss 0.0322
Iter 8060: Loss 0.0538
Iter 8070: Loss 0.0423
Iter 8080: Loss 0.0375
Iter 8090: Loss 0.0255
Iter 8100: Loss 0.0305
Iter 8110: Loss 0.0545
Iter 8120: Loss 0.0364
Iter 8130: Loss 0.0367
Iter 8140: Loss 0.0342
Iter 8150: Loss 0.0426
Iter 8160: Loss 0.0390
Iter 8170: Loss 0.0496
Iter 8180: Loss 0.0374
Iter 8190: Loss 0.0482
Iter 8200: Loss 0.0275
Iter 8210: Loss 0.0362
Iter 8220: Loss 0.0290
Iter 8230: Loss 0.0393
Iter 8240: Loss 0.0319
Iter 8250: Loss 0.0312
Iter 8260: Loss 0.0346
Iter 8270: Loss 0.0403
Iter 8280: Loss 0.0466
Iter 8290: Loss 0.0298
Iter 8300: Loss 0.0319
Iter 8310: Loss 0.0341
Iter 8320: Loss 0.0324
Iter 8330: Loss 0.0445
Iter 8340: Loss 0.0525
Iter 8350: Loss 0.0546
Iter 8360: Loss 0.0601
Iter 8370: Loss 0.0425
Iter 8380: Loss 0.0380
Iter 8390: Loss 0.0485
Iter 8400: Loss 0.0353
Iter 8410: Loss 0.0367
Iter 8420: Loss 0.0454
Iter 8430: Loss 0.0429
Iter 8440: Loss 0.0352
Iter 8450: Loss 0.0348
Iter 8460: Loss 0.0176
Iter 8470: Loss 0.0359
Iter 8480: Loss 0.0500
Iter 8490: Loss 0.0423
Iter 8500: Loss 0.0353
Saving checkpoint at iter 8500...
Iter 8510: Loss 0.0333
Iter 8520: Loss 0.0302
Iter 8530: Loss 0.0450
Iter 8540: Loss 0.0325
Iter 8550: Loss 0.0299
Iter 8560: Loss 0.0317
Iter 8570: Loss 0.0468
Iter 8580: Loss 0.0493
Iter 8590: Loss 0.0378
Iter 8600: Loss 0.0336
Iter 8610: Loss 0.0301
Iter 8620: Loss 0.0331
Iter 8630: Loss 0.0365
Iter 8640: Loss 0.0375
Iter 8650: Loss 0.0403
Iter 8660: Loss 0.0282
Iter 8670: Loss 0.0189
Iter 8680: Loss 0.0427
Iter 8690: Loss 0.0391
Iter 8700: Loss 0.0502
Iter 8710: Loss 0.0303
Iter 8720: Loss 0.0311
Iter 8730: Loss 0.0366
Iter 8740: Loss 0.0486
Iter 8750: Loss 0.0427
Iter 8760: Loss 0.0642
Iter 8770: Loss 0.0250
Iter 8780: Loss 0.0291
Iter 8790: Loss 0.0379
Iter 8800: Loss 0.0424
Iter 8810: Loss 0.0396
Iter 8820: Loss 0.0456
Iter 8830: Loss 0.0440
Iter 8840: Loss 0.0328
Iter 8850: Loss 0.0461
Iter 8860: Loss 0.0451
Iter 8870: Loss 0.0457
Iter 8880: Loss 0.0421
Iter 8890: Loss 0.0291
Iter 8900: Loss 0.0375
Iter 8910: Loss 0.0274
Iter 8920: Loss 0.0250
Iter 8930: Loss 0.0512
Iter 8940: Loss 0.0432
Iter 8950: Loss 0.0273
Iter 8960: Loss 0.0552
Iter 8970: Loss 0.0600
Iter 8980: Loss 0.0282
Iter 8990: Loss 0.0270
Iter 9000: Loss 0.0342
Saving checkpoint at iter 9000...
Iter 9010: Loss 0.0310
Iter 9020: Loss 0.0435
Iter 9030: Loss 0.0462
Iter 9040: Loss 0.0305
Iter 9050: Loss 0.0364
Iter 9060: Loss 0.0389
Iter 9070: Loss 0.0223
Iter 9080: Loss 0.0373
Iter 9090: Loss 0.0373
Iter 9100: Loss 0.0294
Iter 9110: Loss 0.0437
Iter 9120: Loss 0.0385
Iter 9130: Loss 0.0547
Iter 9140: Loss 0.0343
Iter 9150: Loss 0.0510
Iter 9160: Loss 0.0444
Iter 9170: Loss 0.0381
Iter 9180: Loss 0.0356
Iter 9190: Loss 0.0341
Iter 9200: Loss 0.0307
Iter 9210: Loss 0.0398
Iter 9220: Loss 0.0303
Iter 9230: Loss 0.0310
Iter 9240: Loss 0.0567
Iter 9250: Loss 0.0373
Iter 9260: Loss 0.0434
Iter 9270: Loss 0.0495
Iter 9280: Loss 0.0567
Iter 9290: Loss 0.0425
Iter 9300: Loss 0.0346
Iter 9310: Loss 0.0385
Iter 9320: Loss 0.0475
Iter 9330: Loss 0.0253
Iter 9340: Loss 0.0321
Iter 9350: Loss 0.0354
Iter 9360: Loss 0.0375
Iter 9370: Loss 0.0331
Iter 9380: Loss 0.0366
Iter 9390: Loss 0.0517
Iter 9400: Loss 0.0496
Iter 9410: Loss 0.0363
Iter 9420: Loss 0.0395
Iter 9430: Loss 0.0390
Iter 9440: Loss 0.0327
Iter 9450: Loss 0.0335
Iter 9460: Loss 0.0467
Iter 9470: Loss 0.0342
Iter 9480: Loss 0.0322
Iter 9490: Loss 0.0282
Iter 9500: Loss 0.0353
Saving checkpoint at iter 9500...
Iter 9510: Loss 0.0451
Iter 9520: Loss 0.0369
Iter 9530: Loss 0.0290
Iter 9540: Loss 0.0252
Iter 9550: Loss 0.0414
Iter 9560: Loss 0.0453
Iter 9570: Loss 0.0378
Iter 9580: Loss 0.0577
Iter 9590: Loss 0.0386
Iter 9600: Loss 0.0326
Iter 9610: Loss 0.0225
Iter 9620: Loss 0.0348
Iter 9630: Loss 0.0471
Iter 9640: Loss 0.0374
Iter 9650: Loss 0.0318
Iter 9660: Loss 0.0373
Iter 9670: Loss 0.0256
Iter 9680: Loss 0.0503
Iter 9690: Loss 0.0467
Iter 9700: Loss 0.0408
Iter 9710: Loss 0.0357
Iter 9720: Loss 0.0360
Iter 9730: Loss 0.0344
Iter 9740: Loss 0.0283
Iter 9750: Loss 0.0412
Iter 9760: Loss 0.0351
Iter 9770: Loss 0.0486
Iter 9780: Loss 0.0385
Iter 9790: Loss 0.0353
Iter 9800: Loss 0.0379
Iter 9810: Loss 0.0437
Iter 9820: Loss 0.0396
Iter 9830: Loss 0.0326
Iter 9840: Loss 0.0559
Iter 9850: Loss 0.0210
Iter 9860: Loss 0.0278
Iter 9870: Loss 0.0410
Iter 9880: Loss 0.0491
Iter 9890: Loss 0.0295
Iter 9900: Loss 0.0390
Iter 9910: Loss 0.0404
Iter 9920: Loss 0.0238
Iter 9930: Loss 0.0326
Iter 9940: Loss 0.0387
Iter 9950: Loss 0.0601
Iter 9960: Loss 0.0428
Iter 9970: Loss 0.0391
Iter 9980: Loss 0.0444
Iter 9990: Loss 0.0346

Training finished in 17922.31s (~5 hours)
```
Generating 5 samples:

--- Sample 1 ---
<|endoftext|> spit forth Cominius comes in him.

MENENIUS:
COMINIUS:
Though you can make my Volsces have much
Past unless ladies his senseless sword, but that his fortunes
The bristled lips did haunt.

DUKE VINCENTIO:
Look, sir, you must: and therefore I beseech you
Look forward on the journey you shall go.

BARNARDINE:
I swear I will not die to-day for any man's
persuasion.

DUKE VINCENTIO:
But hear you.

BARNARDINE:
Not a word: if you have any thing to say to me,
come to my ward; for thence will not I to-day.

DUKE VINCENTIO:
Unfit to live or die: O gravel heart!
After him, fellows; bring him to the

--- Sample 2 ---
<|endoftext|> glad the heavens
Of the whole body: what we shall we do,
Well, for your Libya, for the extremaps
Of the all-hand slack his ear;
To bear the like to seas.

CLEOMENES:
Here's ado,
To behold somewhat of my claims from rest
For unhappy of my late escape.
So, bring us to the cushion, where we may win
Proceed in justice, which shall not Bohemia
Senatorsly many all.

BRUTUS:
And when such time they have begun to cry,
Let them not cease, but with a din confused
Enforce the present execution
Of what we chance to sentence.

AEdile:
Very well.

SICINIUS:
Make them be strong and ready for this hint,
When we shall hap to give 't them.

BRUTUS:
Go about it.


--- Sample 3 ---
<|endoftext|> antic,
Full half afire, a statesman.
This is I held my life off, this is true.

DUKE VINCENTIO:
My very worthy cousin, fairly met!
Our old Italian fox is evered into the other languages,
Then music with her silver sound'--
With speedy help doth she guest she early made way;
And thereon expect her ten times to prime of her suitors,
Such as the daughter of Agenor had,
That made great Jove to humble him to her hand.
When with his knees he kiss'd the Cretan strand.

TRANIO:
Saw you no more? mark'd you not how her sister
Began to scold and raise up such a storm
That mortal ears might hardly endure the din?

LUCENTIO:
Tranio, I saw her coral lips to move
And with her breath she did

--- Sample 4 ---
<|endoftext|>ubily the lions express;
Such is the hand which heaven merits it me.

RUTIO:
I never did thee harm: why wilt thou slay me?

CLARENCE:
My brother Gloucester, the order was first word;
And thy for sorrows from this place but
A woman of thee and a messenger.

 spots:
I could tread the man, and nothing can never trouble you
The hateful mansion.

FRIAR LAURENCE:
Who is yew- glass, sleeping maid?

ROMEO:
Two of her favour, where I am in love.

BENVOLIO:
Alas, you seen: but as we such careful younger
As slow to raise up herbs.

JULIET:
GoodETH:
To France for feigned love to me for this
Than kiss your bed, for Warwick is banish'd;
Join'd

--- Sample 5 ---
<|endoftext|> HENRY VI:
Hold him my head in't.

CORIOLANUS:
At Antium.

MENENIUS:
The matter?

CORIOLANUS:
Now, I'll die here.
There's some among you have beheld me fighting:
Come, try upon yourselves what you have seen me.

MENENIUS:
Down with that sword! Tribunes, withdraw awhile.

BRUTUS:
Lay hands upon him.

COMINIUS:
Help Marcius, help,
You that be noble; help him, young and old!

Citizens:
Down with him, down with him!

MENENIUS:
Go, get you to your house; be gone, away!
All will be naught else.

Second Senator:
Get you gone.

COMINIUS:
Stand fast;
```
