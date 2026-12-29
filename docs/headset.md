# Working on the headset page

The page a headset (or any browser) opens is plain JavaScript and WebGL 2, with no libraries and no
build step of its own. It lives in `native/crates/studio/src/xr/client/`:

- `index.html`: the page around the picture;
- `js/`: the script, cut into files by what they do. They are **joined in the order of their
  numbers** into one script (`build.rs`), inside one function, so they see each other's names. To add a
  file, give it a number between two others; nothing lists them.
- `models/`: hands and controllers.

The app sends the scene (`xr/scene.rs`: parts, links, a timeline) and the page draws it. A new view
gets into the headset by returning a `Scene`; most need no JavaScript.

## Try a change without building the app

```sh
MODELDIVE_XR_CLIENT=native/crates/studio/src/xr/client modeldive xr
```

The files are read again on every request: reload the page to see the change. Any browser shows the
2-D view; the headset needs `Enter VR`.

## Before you send it

```sh
cat native/crates/studio/src/xr/client/js/*.js | node --check -
node scripts/test_xr.mjs
cd native && cargo test -p modeldive-studio --test xr --test xr_page_strings
```

Every word a person reads goes through `T('…')`, is listed in `PAGE_STRINGS` (`xr/server.rs`) and has a
line in each language file; the last test says which one is missing.

## What is where

| File | What it does |
|---|---|
| `010_state.js` | what the page knows; settings; small helpers |
| `020_math.js` | vectors and matrices |
| `030_webgl.js` | shaders, buffers |
| `040_post_processing.js` | glow and tone |
| `050_what_is_shown.js` | filters, levels of detail, drawing the scene |
| `060_picking.js` | what a ray points at |
| `070_panels.js` | values written on parts |
| `080_actions.js` | calls to the app, prompts, search |
| `090_side_panel.js` | the page beside the 2-D view |
| `100_menu.js` | the menu and its tabs |
| `110_connection.js` | pairing and the socket |
| `120_view_2d.js` | orbit and keys in a browser |
| `130_grab_parts.js` | taking a part in the hand |
| `140_augmented_reality.js` | placing in the room |
| `150_room_marks.js` | finding the same room again |
| `160_placement.js` | where the model stands, reticle, doors round you |
| `170_tokenizer.js` | text to pieces to numbers, in four steps |
| `180_datasets.js` | cards, signs and boards of a dataset |
| `190_surfaces.js` | finding a table or floor |
| `200_inside.js` | human scale, dive, titles, stepping, play |
| `210_selection.js` | box and rule selection, silencing, steering |
| `220_session.js` | entering and leaving VR and AR |
| `230_solid_forms.js` | molecules, living-cell processes, algorithms, dataset islands |
| `240_networks.js` | networks and graphs as machines |
| `250_run_board.js` | what goes in, what comes out |
| `260_lobby.js` | the entrance and its doors |
| `270_learning.js` | lessons and equations boards |
| `280_models_shelf.js` | the list of models with moving pictures |
| `290_option_cards.js` | a picture and a sentence for each choice |
| `300_assistant.js` | asking from inside |
| `310_pages_and_picks.js` | app pages as a board; lists to choose from |
| `320_dock.js` | the desk of buttons, journey, one part alone |
| `330_movement.js` | sticks, hands, walking, flying |
| `340_hands_and_controllers.js` | their models |
| `350_hall.js` | a text model as a place |
| `360_console_2d.js` | the console of the 2-D page |
| `370_token_and_embedding.js` | token and embedding scenes |
| `380_rooms.js` | each view as a room |
| `390_world.js` | doors between rooms |
| `400_tokens_live.js` | tokens while you type |
| `410_embedding_tools.js` | neighbours, analogies |
| `420_console_vr.js` | the console in the headset |
| `430_what_parts_are_like.js` | looks that follow what a part does |
| `440_focus.js` | finding a part and looking at it alone |
| `450_detail.js` | what a part is, from its weights |
| `460_workbench.js` | boards beside a part |
| `470_start.js` | keyboard, first frame |
