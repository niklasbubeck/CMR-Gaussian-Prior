# docs

This folder is served by GitHub Pages and also holds the written documentation.

**Project page** (static, no build step): `index.html`, `style.css`, `app.js` and `data/`.

```bash
cd docs && python3 -m http.server 8000 --bind 127.0.0.1      # then open http://localhost:8000
```

URL options: `?still` (the race does not start by itself), `?rt=8` (the race at 8 s).

The example exam is one UK Biobank participant from the test split, shown as rendered images only. The page holds no
participant identifier, no image volume and no fitted representation of that participant.

**Documentation**: [data.md](data.md) (what the code reads and how derived data is built), [method.md](method.md)
(where each part of the paper lives in the code), [reproduce.md](reproduce.md) (how the paper's numbers were produced).
