# conta-breja · Pingo — Design System & Micro-Copy Spec

> **Vibe:** Duolingo warmth × Cash App boldness × Teenage Engineering tactility × Playdate charm × Nubank human PT-BR.  
> **Not:** sterile enterprise SaaS, cold corporate Apple gray, or spreadsheet ERP.  
> **North Star:** *“STOP MAKING YOUR MONEY MAKING HARD! KEEP CONTROL OF YOUR SHEKELS!”*

---

## 1. Mascot Direction — **Pingo**

**Winning Concept (Cycle 3 Hybrid):** *Frosty Plush Boteco Can*  
- **Cycle 1 (explored):** Pure fluffy frosty retro soda can (Meta Muse-like plush). Super huggable, but lacked unmistakable Brazilian boteco/beer signifiers.  
- **Cycle 2 (explored):** Pure frothy glass chope mug with beach sunglasses. Very boteco, but harder to stay plush-toy adorable and shades hid eye expressions.  
- **Cycle 3 (selected):** Chubby, huggable **retro frosty-ice-white/cyan plush aluminum can** (no logos/text) with a **billowy creamy white beer-foam crown**, a **tilted golden serrated bottle-cap (`tampinha`) beret (`#F59E0B`)**, **tiny amber beach sunglasses pushed up on the foam forehead** (so big glossy dark-navy eyes + `#FB7185` rosy blush stay 100% expressive in every state!), and a single **lager-amber horizontal belly band**.

### Verified Asset States (`/static/pingo/`)
All 4 studio-grade multi-layer SVGs share an identical `viewBox="0 0 200 200"` character rig with transparent backgrounds (soft frosty radial aura, zero harsh boxes) so they integrate seamlessly onto both `#0B1220` and `#131E33` at hero scale and 44–52px header avatar size. Visual sheet: `/static/pingo/preview.html`.

| File | Mood Trigger | Where Used |
|---|---|---|
| `/static/pingo/pingo_idle.svg` | Friendly wave & smile | Empty state hero, header idle avatar, resting dock badge |
| `/static/pingo/pingo_scan.svg` | Magnifying glass focus, cyan glint, KYC brackets | Burst camera overlay, scanning spinner, shelf analysis |
| `/static/pingo/pingo_celebrate.svg` | Ecstatic cheering, popped golden cap & fizz burst | Audit confirmed, new best HES record, high-value R$ streak |
| `/static/pingo/pingo_note.svg` | Pocket notebook, chunky pencil & ✓ bubble | User taps FP to delete box, adds missed pin, saves correction |

---

## 2. Color Tokens

### Core Palette (Chilled Navy Dark Mode — OLED-Friendly Bar Lighting)
```css
:root {
  /* Surfaces */
  --bg:           #0B1220; /* Chilled Navy — matches Pingo PNG bg 1:1 */
  --surface:      #131E33; /* Frosted Slate Card */
  --surface-2:    #1C2A45; /* Raised Tactile Control */
  --surface-3:    #253759; /* Pressed / Hover Slate */
  --border:       #2B3E61; /* Crisp Hairline */
  --border-hi:    rgba(186, 230, 253, 0.16); /* Inner top bevel highlight */

  /* Typography */
  --text:         #F8FAFC; /* Ice White */
  --text-soft:    #CBD5E1; /* Chilled Mist */
  --muted:        #94A3B8; /* Frosted Steel */

  /* Brand & Semantic */
  --ice:          #38BDF8; /* Primary Action / Active / Focus Ring */
  --ice-deep:     #0284C7; /* Chunky Button 3D Lip */
  --amber:        #F59E0B; /* Lager Amber / Shekels R$ / Searching / Cap Beret */
  --amber-deep:   #B45309; /* Chunky Amber Lip */
  --amber-glow:   #FDE68A; /* Fizz Sparkle / Hero R$ Highlight */
  --mint:         #22C55E; /* Verified / Locked / Sharp / Confirm */
  --mint-deep:    #15803D; /* Chunky Mint Lip */
  --coral:        #FB7185; /* False Positive Delete / Blush / Alert */
  --coral-deep:   #BE123C; /* Chunky Coral Lip */
}
```

### Distinct SKU Badge Colors (All 13 Named SKUs + `outro_breja` Fallback)
Synchronized with `catalog.py`. Tuned so **no two red/orange/blue SKUs collide visually** on a crowded fridge shelf at 10px tag size.

| `sku_id` | Short Label | Hex | Text Ink | Category | Visual Cue |
|---|---|---|---|---|---|
| `heineken_330` | Heineken | `#22C55E` | `#052E16` | cerveja | Classic green glass |
| `amstel_355` | Amstel | `#EF4444` | `#FFFFFF` | cerveja | Red crest |
| `praya_355` | Praya | `#F59E0B` | `#1C1917` | cerveja | Warm witbier amber |
| `fys_limao_zero` | FYS Limão | `#EAB308` | `#1C1917` | refri | Sicilian lemon yellow |
| `fys_laranja` | FYS Laranja | `#F97316` | `#1C1917` | refri | Bright citrus orange |
| `fys_guarana` | FYS Guaraná | `#84CC16` | `#1A2E05` | refri | Fresh lime-guarana green *(separates from Coca/Amstel)* |
| `coca_350` | Coca-Cola | `#E11D48` | `#FFFFFF` | refri | Iconic crimson cola *(separates from Amstel `#EF4444`)* |
| `redbull_250` | Red Bull | `#60A5FA` | `#0B1220` | refri | Cool silver-blue energy |
| `agua_500` | Água | `#38BDF8` | `#0B1220` | agua | Pure ice cyan |
| `aperol_750` | Aperol | `#FB923C` | `#1C1917` | destilado | Spritz neon tangerine (dashed border for high-value R$!) |
| `xeque_mate` | Xeque Mate | `#14B8A6` | `#042F2E` | cerveja | Mate teal |
| `fardo_agua_12x` | Fardo Água ×12 | `#0EA5E9` | `#FFFFFF` | pack | Deep pack sky *(double-border pill)* |
| `pack_amstel_6x` | 6pk Amstel ×6 | `#EC4899` | `#FFFFFF` | pack | Hot berry carrier *(separates from single Amstel)* |
| `outro_breja` | Outra | `#A78BFA` | `#1E1B4B` | cerveja | Soft lavender catch-all |

---

## 3. Typography Pairing

Load via Google Fonts (with graceful local fallback for offline PWA):
- **Display & UI Headings:** `Nunito` (weights `700`, `800`, `900`) — rounded, chunky, friendly, Duolingo-grade charm.
- **Body & Controls:** `Plus Jakarta Sans` (weights `500`, `600`, `700`) — geometric warmth with crisp mobile legibility.
- **Numbers, Counts & R$ Shekels:** `JetBrains Mono` or `Plus Jakarta Sans` with **mandatory `font-variant-numeric: tabular-nums lining-nums`**.

```css
--font-display: "Nunito", ui-rounded, "SF Pro Rounded", -apple-system, sans-serif;
--font-body:    "Plus Jakarta Sans", "Inter", -apple-system, sans-serif;
--font-mono:    "JetBrains Mono", ui-monospace, monospace;
```

### Scale & Rules
- **Hero Shekel Value (`R$ 1.248,50`):** `clamp(26px, 6vw, 34px)`, `900`, `tabular-nums`, tracking `-0.03em`, amber glow `#FDE68A`.
- **Dock Count Pill (`42`):** `22px`, `900`, `tabular-nums`, line-height `1.0`.
- **Button Label:** `14px–15px`, `800`, slight tracking `+0.01em`. Never uppercase long CTAs.
- **SKU Box Tag:** `10px`, `800`, rounded `6px`, `padding: 2px 5px`, subtle `1px solid rgba(0,0,0,0.22)`.
- **Micro-copy Toast:** `13px`, `700`, max 2 short lines, high contrast pill.

---

## 4. Persona-Style Multi-Shot Camera Ring Choreography

The burst scanner treats shelf scanning like a joyful, zero-guesswork KYC check—auto-capturing crisp frames without making bartenders hunt for a shutter button in a dim bar.

### State Machine (Ring + Reticle + Haptics + Copy)
| State | Ring Visual | Corner Brackets | Status Pill Copy (PT-BR) | Transition |
|---|---|---|---|---|
| **1. Searching** | Dashed rotating ring (`stroke-dasharray: 12 10`), `--amber` `#F59E0B`, slow pulse `1.6s` | Expanding softly | `"Enquadra a prateleira 👀"` / `"Aproxima um pouquinho"` | Laplacian sharpness ≥ threshold & low glare |
| **2. Steady / Evaluating** | Smooth SVG progress arc filling clockwise, `--ice` → `--amber-glow` | Snapping inward | `"Segura firme…"` | Held sharp for `260ms` |
| **3. Locked & Sharp** | Solid glowing ring, `--mint` `#22C55E`, scale `1.0 → 0.96 → 1.03` spring | Tight crisp glow | `"TÁ NÍTIDO! 📸"` | Auto-trigger shutter |
| **4. Flash Shutter** | Full-frame white flash overlay `rgba(255,255,255,0.85)` fading over `140ms` + subtle `scale(0.985)` recoil | Brief white flash | `"+1 foto no rolo!"` | Immediately queue frame |
| **5. Filmstrip Slide** | Captured thumbnail shrinks & arcs (`cubic-bezier(0.22, 1.35, 0.36, 1)`) into bottom horizontal filmstrip pill stack (`1/4`, `2/4`…) | Resets to amber searching | `"Desliza p/ próxima prateleira →"` | Ready for next shelf (or Done!) |
| **6. Too Dark / Glare** | Gentle coral wiggle (`±4px`, `220ms`), `--coral` `#FB7185` | Amber warning | `"Muita luz no vidro — inclina leve"` | Auto-recovers |

**Haptics (`navigator.vibrate`, guarded):**
- Locked: `[12]` (crisp tick)
- Shutter snap: `[24, 18, 12]` (mechanical double-clack)
- Shelf done / Burst complete: `[18, 30, 36]`

**Accessibility:** Honor `prefers-reduced-motion: reduce` (swap scale/slide bounce for crisp `120ms` opacity crossfades).

---

## 5. Tactile Hardware Buttons & Spring Animation Rules

Inspired by **Teenage Engineering** keycaps + **Duolingo** chunky 3D buttons: every tappable control has **physical thickness (`border-bottom: 4px`)** that **physically depresses** under the thumb.

```css
/* Standard Tactile Spring */
--spring-pop:   cubic-bezier(0.34, 1.56, 0.64, 1); /* bouncy overshoot */
--spring-snappy: cubic-bezier(0.22, 1.35, 0.36, 1); /* quick tactile settle */
--ease-out:     cubic-bezier(0.16, 1, 0.3, 1);     /* sheet / drawer glide */

/* Chunky Pressable Primary Button */
.btn-tactile {
  border-radius: 14px;
  border: 1.5px solid var(--border-hi);
  border-bottom: 4px solid var(--ice-deep);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), 0 6px 16px rgba(0,0,0,0.30);
  transition: transform 90ms var(--spring-snappy), border-bottom-width 90ms ease, filter 120ms ease;
}
.btn-tactile:active {
  transform: translateY(3px) scale(0.975);
  border-bottom-width: 1px;
  filter: brightness(1.06);
}
```

### Key Motion Beats
1. **Pin Drop (`+1 breja`):** Scale `0.2 → 1.18 → 1.0` over `220ms` `--spring-pop`, tiny cyan ripple ring expands `1 → 2.2` and fades (`300ms`).
2. **FP Flick Delete:** Box flashes `--coral`, tilts `-8deg`, scales `1.0 → 0.0` over `180ms` while Pingo flips to `pingo_note.png` for `1.2s`.
3. **Shekel Ticker Roll (`R$`):** Count-up tween (`260ms`, ease-out cubic) whenever total units or R$ value changes, paired with brief `#FDE68A` flash.
4. **Pingo Avatar Idle:** Subtle gentle breathing bob (`translateY(0 → -3px)`, `2.8s ease-in-out infinite`). Never distracting during scanning.
5. **Confirm Celebration:** Burst of 14–18 tiny golden amber & mint confetti dots radiating from the Confirm button (`550ms`, zero blocking modal).

---

## 6. Gamified Web Audio API Synthesizer Spec

Zero external MP3s needed — pure Web Audio API synthesizer unlocked on first user tap (`AudioContext.resume()`). Respect a persistent mute toggle icon (`🔊`/`🔇`, default ON on interaction).

| Sound Cue | Synthesis Recipe | Frequencies / Notes | Duration & Envelope |
|---|---|---|---|
| **1. Shutter Click** *(TE mechanical)* | Bandpass-filtered white noise burst + crisp body click sine | Noise BP `2200 Hz` (`Q=2.8`) + Sine `190 → 55 Hz` | Noise `38ms` exp decay to `0.001`; Sine `45ms` exp decay, gain `0.28` |
| **2. Cap Pop (`*tssss!*`)** *(beer open)* | Low-end cork pop sine sweep + high-pass fizzy noise hiss | Sine `160 → 520 → 95 Hz` + Noise HP `3800 Hz` (`Q=1.2`) | Pop `65ms` peak `0.32`; Fizz delayed `35ms`, attack `15ms`, decay `240ms`, gain `0.14` |
| **3. Ascending SKU Combo Chime** *(each tap/pin)* | Triangle wave + soft harmonic sine overtone; pitch climbs with streak `n` | Pentatonic C major: `C5 (523)`, `D5 (587)`, `E5 (659)`, `G5 (784)`, `A5 (880)`, `C6 (1047)`, `D6 (1175)`, `E6 (1319)` — capped at `E6` | Attack `6ms`, decay `150ms`, gain `0.18`; resets if idle `> 2.5s` |
| **4. Coin / Shekel Clink** *(R$ total bump)* | Two staggered metallic sine partials with light detune | Hit 1: `B5 (988 Hz)` + `E6 (1319 Hz)`; Hit 2 (`+55ms`): `E6 (1319 Hz)` + `B6 (1976 Hz)` | Attack `3ms`, decay `160ms` / `210ms`, gain `0.13` |
| **5. Celebrate Fanfare** *(audit confirmed)* | Bright triangle + sine major-9 arpeggio + tiny fizz tail | `C5 (523)` → `E5 (659)` → `G5 (784)` → `B5 (988)` → `C6 (1047)` (`55ms` apart) | Each note `220ms` decay; final chord holds `380ms` + soft fizz tail `260ms`, master gain `0.20` |
| **6. FP Flick Pop** *(remove false positive)* | Short rubbery downward pitch-bend sine | `420 → 165 Hz` | Attack `4ms`, exp decay `95ms`, gain `0.20` (friendly, never harsh error buzzer!) |

---

## 7. Pingo Micro-Copy Guide

**Voice:** Friendly Brazilian boteco partner who guards your cash. Short, punchy, warm PT-BR, zero AI/ML jargon on main surfaces (keep HES / CLIP / DSPy tucked inside the Brain drawer). Occasional cheeky English slogan energy for the money/shekels theme!

| Moment | Pingo State | Copy |
|---|---|---|
| Empty / First Load | `pingo_idle` | **“Fala! Eu sou o Pingo.”** / *“Enquadra a geladeira que eu conto cada breja — e protejo seus shekels!”* |
| Hero Tagline | `pingo_idle` | *“Menos prancheta, mais caixa cheio. Control your shekels!”* |
| Camera Searching | `pingo_scan` | *“Procurando as geladas… enquadra reto!”* |
| Camera Locked | `pingo_scan` | *“TÁ NÍTIDO! 📸”* |
| Burst Frame Saved | `pingo_scan` | *“Cliquei! Passa pra próxima prateleira →”* |
| Scan Result Ready | `pingo_idle` | *“Achei **{N} brejas** ({R$ X,XX}). Bateu?”* |
| False Positive Deleted | `pingo_note` | *“Anotado! Da próxima eu não caio nessa.”* |
| Missed Bottle Pinned | `pingo_note` | *“Boa! +1 no estoque (+R$ {val}).”* |
| Undo | `pingo_note` | *“Voltei atrás! Sem estresse.”* |
| Confirm Audit | `pingo_celebrate` | *“Fechou! **{N} geladas · R$ {total}** no controle. Shekels protegidos! 🪙”* |
| High Accuracy Streak | `pingo_celebrate` | *“De primeira! Tô ficando afiado hein!”* |
| Brain Drawer Subtitle | `pingo_note` | *“Cada toque seu me deixa mais esperto — e o estoque mais certinho.”* |
| Error / Offline | `pingo_note` | *“Ops, geladeira escorregou! Tenta de novo?”* |

---

## 8. Layout & Spacing Quick Reference

- **Touch targets:** minimum `44×44px` (`48px` on sticky bottom dock buttons for wet/cold thumbs!).
- **Border radius:** `8px` tags · `12px` thumbnails · `14px` tactile buttons · `18px` hero cards · `999px` status pills & Pingo avatar.
- **Sticky Bottom Cold-Thumb Dock:** Displays `[Unit Count]` + `[R$ Shekels]` + `[↩ Desfazer]` + `[✓ Confirmar]`. Safe-area padded: `padding-bottom: max(12px, env(safe-area-inset-bottom))`.
- **Background Blending Check:** SVGs have transparent backgrounds with subtle radial frosty auras (no hard boxes) and look crisp on both `--bg` (`#0B1220`) and `--surface` (`#131E33`). For header avatar pills, wrap Pingo in a circular `--bg` badge (`border: 2px solid var(--border-hi)`).
