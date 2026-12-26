# Course artwork and media

The masthead is a conceptual illustration. The numerical playground draws its own surface from the loss equation.

- [Loss landscape](docs/assets/landscape.webp) was generated with the built-in GPT Image tool and encoded as WebP at quality 94.
- [Repository cover](artwork/banner.png) combines the artwork and the site typography. Regenerate with `node artwork/banner.js` after the browser test prerequisites are installed.
- [Module diagrams](docs/plates.js) use original SVG geometry. [Interactive figures](docs/playground.js) use JavaScript and canvas. They require no hosted font or graphics service.
- [Short films](docs/media/) use the same calculations as the experiments. To regenerate them, install FFmpeg with libx264 and libvpx-vp9, run `npm ci` and `npx playwright install chromium`, then `node scripts/films.js`. The video tracks are silent. Captions and transcripts are included. The narrated replay pairs frames with speech from the browser's selected voice. The sampling lab generates a separate three-second PCM WAV directly from its sine-wave settings.
- [Validation curves](docs/assets/curves.png) are the Matplotlib output of [the plotting lab](docs/labs/plots.py).

## Illustration prompt

Use case: stylized-concept
Asset type: editorial illustration to occupy the right half of a PyTorch course masthead, also a repository cover.
Create a beautiful landscape 16:9 vintage computer science textbook plate on warm, nearly white ivory paper. A single dramatic flowing 3D mathematical loss landscape, two high asymmetric peaks and a saddle valley made of a precisely drawn extremely fine inky black curved wireframe grid. Bold vermilion-orange printing on the silhouetted faces of one peak and the foreground valley, with cream highlights. Across the surface a dotted descending trajectory with several prominent solid orange ball waypoints. Thin black isometric axes extend past the surface, a few projection guides and sparse black crosshairs. A large flat printed vermilion sun disc floats in the upper right behind the highest mesh summit. Dramatic perspective, midcentury Swiss scientific graphic design, lightly distressed screenprinted halftone ink, confident and crisp, limited black, warm white, and vivid orange palette. Well centered, strong recognizable silhouette, wide composition, whole drawing visible with clean blank paper margins around all sides. No text, no numbers, no letters, no legend, no frame, no logos, no gradients or shadows on the background, no scenery, no UI, no book mockup.

## Third-party assets

[DM Sans](docs/assets/DM-Sans-LICENSE.txt) and [Newsreader](docs/assets/Newsreader-LICENSE.txt) are distributed under their SIL Open Font Licenses. [Lucide](docs/assets/Lucide-LICENSE.txt) supplies the symbols in the icon sprite. Those files retain their own license terms. PyTorch Atlas is an independent education project. References to PyTorch and other tools identify the technologies taught here.
