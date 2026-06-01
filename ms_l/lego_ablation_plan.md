# Lego Ablation Plan

Dataset root: `/home/N1_3090U2/gaussian-splatting/data/input/lego`

Suggested output root: `/home/N1_3090U2/gaussian-splatting/data/output/lego_ablation`

## Run order

1. Baseline
   - Plain split path
   - Depth reinitialization disabled
   - Double pruning disabled

2. Depth Reinitialization
   - Plain split path
   - Enable one depth reinit stage around iteration 2000

3. Center-Satellite Split
   - Satellite split path
   - Depth reinitialization disabled
   - Double pruning disabled

4. Double Pruning
   - Plain split path
   - Enable the two pruning stages

5. Full Method
   - Satellite split path
   - Enable depth reinitialization
   - Enable the two pruning stages

## Recommended metrics

- PSNR
- SSIM
- LPIPS
- Peak GPU memory
- Iteration time
- Final Gaussian count

## Commands

Preview the generated commands:

```bash
python run_lego_ablation.py --mode all
```

Run one variant:

```bash
python run_lego_ablation.py --mode full --execute
```
