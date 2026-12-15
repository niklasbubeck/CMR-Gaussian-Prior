# Project page

Static page, no build step: `index.html`, `style.css`, `app.js` and `data/`.

```bash
cd site && python3 -m http.server 8000 --bind 127.0.0.1      # then open http://localhost:8000
```

URL options: `?still` (the race does not start by itself), `?rt=8` (the race at 8 s).

The example exam is one UK Biobank participant from the test split, shown as rendered images only. The page holds no
participant identifier, no image volume and no fitted representation of that participant.
