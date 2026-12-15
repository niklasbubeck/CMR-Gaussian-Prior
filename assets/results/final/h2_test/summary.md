# h2_ot on the test split (one sample per subject, 50 Euler steps, lambda_PG = 0)

## keep2: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 12.605 | 0.294 | 0.240 | - | - |
| ours (h2_ot) | 29.682 | 17.835 | 0.621 | 0.188 | 15.821 | 0.715 |
| per-subject fit (saw every SAX slice) | 32.617 | 32.664 | 0.934 | 0.037 | 16.246 | 0.738 |

## keep3: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 14.732 | 0.394 | 0.179 | - | - |
| ours (h2_ot) | 29.442 | 20.058 | 0.694 | 0.155 | 16.469 | 0.739 |
| per-subject fit (saw every SAX slice) | 32.661 | 32.648 | 0.934 | 0.037 | 16.246 | 0.738 |

## keep4: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 16.202 | 0.468 | 0.154 | - | - |
| ours (h2_ot) | 29.127 | 21.173 | 0.726 | 0.138 | 16.707 | 0.749 |
| per-subject fit (saw every SAX slice) | 32.671 | 32.640 | 0.934 | 0.037 | 16.246 | 0.738 |

## keep5: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 17.399 | 0.526 | 0.141 | - | - |
| ours (h2_ot) | 28.801 | 21.894 | 0.746 | 0.128 | 16.845 | 0.755 |
| per-subject fit (saw every SAX slice) | 32.651 | 32.650 | 0.934 | 0.037 | 16.246 | 0.738 |

## keep6: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 17.621 | 0.536 | 0.140 | - | - |
| ours (h2_ot) | 28.555 | 22.094 | 0.751 | 0.128 | 16.879 | 0.757 |
| per-subject fit (saw every SAX slice) | 32.667 | 32.627 | 0.934 | 0.037 | 16.246 | 0.738 |

## keep7: 98 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 17.810 | 0.543 | 0.134 | - | - |
| ours (h2_ot) | 28.351 | 22.420 | 0.761 | 0.124 | 16.877 | 0.757 |
| per-subject fit (saw every SAX slice) | 32.650 | 32.594 | 0.933 | 0.037 | 16.243 | 0.737 |

## keep8: 83 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 17.854 | 0.549 | 0.133 | - | - |
| ours (h2_ot) | 28.224 | 22.750 | 0.771 | 0.126 | 16.915 | 0.757 |
| per-subject fit (saw every SAX slice) | 32.559 | 32.615 | 0.933 | 0.037 | 16.294 | 0.736 |

## stride2: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 17.177 | 0.531 | 0.140 | - | - |
| ours (h2_ot) | 28.797 | 21.708 | 0.744 | 0.130 | 16.784 | 0.753 |
| per-subject fit (saw every SAX slice) | 32.602 | 32.706 | 0.935 | 0.037 | 16.246 | 0.738 |

## stride3: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 15.603 | 0.454 | 0.154 | - | - |
| ours (h2_ot) | 29.316 | 20.757 | 0.715 | 0.143 | 16.612 | 0.745 |
| per-subject fit (saw every SAX slice) | 32.609 | 32.678 | 0.935 | 0.037 | 16.246 | 0.738 |

## stride4: 100 subjects, checkpoint step 436000

| | PSNR input | PSNR held-out | SSIM held-out | LPIPS held-out | PSNR LAX | SSIM LAX |
|---|---|---|---|---|---|---|
| linear interpolation | - | 14.673 | 0.403 | 0.174 | - | - |
| ours (h2_ot) | 29.460 | 20.008 | 0.693 | 0.155 | 16.399 | 0.737 |
| per-subject fit (saw every SAX slice) | 32.598 | 32.675 | 0.935 | 0.037 | 16.246 | 0.738 |

