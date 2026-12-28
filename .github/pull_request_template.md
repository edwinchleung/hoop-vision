## Summary

-

## Verify

```bash
uv run python scripts/verify.py
```

## Never-commit checklist

- [ ] No videos (`*.mp4`, `*.avi`, `*.mov`, `*.mkv`, `*.webm`, `*.ogv`)
- [ ] No weights (`*.pt`, `*.pth`, `*.onnx`, `*.task`)
- [ ] No arrays (`*.npz`, `*.npy`)
- [ ] No secrets (`.env`, `.env.*` except `.env.example`)
- [ ] No local catalog (`data/catalog/*.sqlite`)
- [ ] No library index (`data/library/library.json`)
