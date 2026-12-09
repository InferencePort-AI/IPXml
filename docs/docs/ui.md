---
id: ui
title: UI Rendering
---

The UI is generated dynamically based on the schema. Desktop mode supports declared layout rows. Browser mode displays inputs and outputs in manifest order, with no client-side script.

## Input Types

- `text`, `textarea`
- `number`, `int`, `float`
- `number_list` / `number_vector` / `vector` (grouped numeric fields)
- `bool` / `checkbox`
- `multiple_choice`, `multi_select`
- `image`, `audio`, `video`, `file`, `path` (desktop file selection; browser upload only)

## Output Types

- `text`, `label`
- `number`
- `image`, `audio`, `video`, `file`, `path`
- `scores` / `classes` (ranked labels)

You can declare **multiple outputs**. Browser media outputs are not rendered in the preview; use desktop mode. Text fields can be used for UI controls and conditions, but the ONNX runner does not tokenize arbitrary text.

## Conditional Rendering

Components can be shown/hidden with `when` or `rules`.

```yaml
- id: advanced_input
  label: Advanced Input
  type: number
  when: "mode == \"advanced\""
```

## Layout

```yaml
layout:
  rows:
    - components: [input_id]
    - components: [output_id]
```
