Fast16 incremental upgrade
- Alternative source-mapped OCR sentence spans for trusted OCR; compare full token cost against line-level result and retain smaller candidate.
- Prompt AST includes simple list items; singleton eligible scopes are embedded, but comparisons and deletion remain scope-local.
- Retains Fast15 lossless PNG, original image preservation, audio delta, interactive UI and mandatory neural validation paths.
- Not implemented: JPEG optimization, PSNR/SSIM, major OCR/PDF performance redesign, ablation, real speech benchmark. Real checkpoint and user file results require Kaggle execution.
