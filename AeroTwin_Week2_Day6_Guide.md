# AeroTwin — Week 2, Day 6: Connect the PINN to a 3D heatmap

## Today's outcome

Export a temperature slice from your audited Day 4 checkpoint, load it in a
React + Three.js viewer, and verify that coordinates, temperatures and colors
agree. The viewer supports rotation, zoom, sample inspection, and separate
Prediction, Reference and Absolute error views.

This package includes a separate `day6_dashboard` React app so its installation
path is explicit. The reusable viewer can also be added to your existing Vite
React dashboard; see the integration section below.

## 1. Requirements

Your own Day 4 training and Day 5 audit must have completed. These files must
be available in `C:\Aero twin\backend\week2`:

| Relative path | Purpose |
| --- | --- |
| `audit_pinn.py` | Day 5's checkpoint loader and prediction helpers |
| `outputs/day4/pinn_model.pth` | The selected trained model |
| `outputs/day4/training_metrics.json` | Its matching training report |
| `outputs/day5/audit_metrics.json` | The completed audit of that same checkpoint |

Use the same Python environment that completed Day 5. The frontend requires
Node.js 20.19+ within the 20.x release line, or Node.js 22.12+; the packaged Vite
7 project records its supported Node range in `package.json`.

The dashboard displays recorded audit measurements. A completed audit does
not automatically establish an engineering accuracy target.

## 2. Download and extract the package

Download `AeroTwin_Week2_Day6.zip` into your Windows Downloads folder. The
archive contains these project-relative paths:

| Archive entry | Where extraction places it |
| --- | --- |
| `backend/week2/export_temperature.py` | `C:\Aero twin\backend\week2\export_temperature.py` |
| `day6_dashboard/` | `C:\Aero twin\day6_dashboard` |
| `AeroTwin_Week2_Day6_Guide.md` | Project root |

In VS Code's PowerShell terminal, run:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\AeroTwin_Week2_Day6.zip" -DestinationPath "C:\Aero twin" -Force
```

If your browser saved the ZIP somewhere else, use that actual path. The ZIP
filename must not have an extra `(1)` suffix in the command. You can also use
Windows Explorer to extract the archive and copy its `backend` and
`day6_dashboard` folders into `C:\Aero twin`.

The archive contains the new exporter, frontend source and guide. Model
weights and exported temperatures are generated from your project.

## 3. Check the files

Run these commands one at a time:

```powershell
cd "C:\Aero twin\backend\week2"
```

```powershell
Test-Path .\export_temperature.py
```

```powershell
Test-Path .\outputs\day4\pinn_model.pth
```

```powershell
Test-Path .\outputs\day5\audit_metrics.json
```

All three checks should print `True`. If your earlier training/audit has not
been completed, finish those steps first. An existing run in another folder
can be selected with the exporter's `--checkpoint` and `--audit-report`
options, keeping the checkpoint's matching training report beside it.

## 4. Export your model predictions

```powershell
python export_temperature.py
```

The default display is a 65 by 65 grid, containing 4,225 coordinates on the
plane `z=0.5` at raw time `t=0.5`. Coordinates and time use the synthetic
problem's normalized simulation units, not calibrated metres or seconds.

Each grid point receives three values:

1. Temperature predicted by your saved PINN.
2. Temperature from the analytical reference solution.
3. Absolute difference between the two temperatures.

The exporter checks that Day 4 and Day 5 refer to the same checkpoint and
matching reports. It checks the sample order and JSON round trip. It evaluates
only the display grid; it does not rerun training or the reserved test audit.

Successful completion ends with:

```text
WEEK 2 - DAY 6 EXPORT FINISHED
```

The generated files are:

| File | Contents |
| --- | --- |
| `outputs/day6/thermal_slice.json` | Coordinates, predicted/reference temperatures, errors and matching audit metadata |
| `outputs/day6/export_summary.json` | Grid settings, numerical checks and checkpoint identity |

## 5. Give the frontend its data file

While still in the `backend\week2` folder, run:

```powershell
Copy-Item .\outputs\day6\thermal_slice.json "..\..\day6_dashboard\public\thermal_slice.json" -Force
```

Then check it:

```powershell
Test-Path "..\..\day6_dashboard\public\thermal_slice.json"
```

Expected result: `True`.

Vite serves files in its `public` folder at the application root. The frontend
loads this JSON as a saved snapshot. It does not connect to a live Python
service or stream new predictions automatically.

## 6. Start the dashboard

```powershell
cd "C:\Aero twin\day6_dashboard"
```

```powershell
node --version
```

```powershell
npm.cmd ci
```

```powershell
npm.cmd run dev
```

`npm.cmd ci` installs the versions recorded by the included lock file. This
package uses the Windows command executable directly in PowerShell.

Open the **Local** URL printed in the terminal. The configured port is 5174,
usually:

```text
http://127.0.0.1:5174
```

If port 5174 is already in use, run `npm.cmd run dev -- --port 5175` and open
the Local URL it prints. Keep this terminal running while using the viewer.
Stop it with `Ctrl+C` when done.

## 7. What to check in the viewer

| Action | Expected behavior |
| --- | --- |
| Open Prediction | The plane's vertex colors come from the exported PINN temperatures |
| Switch to Reference | The same geometry shows the analytical solution using the same temperature scale |
| Switch to Absolute error | The plane shows the size of each prediction error using a separate error scale |
| Drag the view | The camera rotates around the cube and slice |
| Scroll | The camera zooms |
| Inspect the center sample | Coordinates are `x=0.5, y=0.5, z=0.5, t=0.5` with default export settings |
| Select another sample | Coordinates and all three values change to that exported sample |
| Reset the view | The camera returns to the initial viewing position |

At the default center, the analytical reference is approximately
**347.700880 degrees C**:

\[
T_*(0.5,0.5,0.5,0.5)=300+100e^{-3\pi^2(0.05)(0.5)}.
\]

This is a reference calculation, not a claimed model prediction. Your PINN's
value can differ. Compare the displayed value against `rendering_checks` in
the exported JSON or the exporter terminal output.

The inspector identifies the nearest exported sample. Smooth color between
vertices is a rendering interpolation; it is not an additional network
prediction evaluated at every display pixel.

## 8. Why this uses an interior cube slice

The current PDE and training coordinates describe a unit cube. The exact
boundary temperature on all six exterior faces is 300 degrees C, so its
exterior alone does not show the useful interior temperature variation.

The slice preserves the model's actual coordinate domain. Applying these
numbers to a differently shaped blade without a defined mapping and matching
physical boundary conditions would not establish a valid blade simulation.
Real turbine CAD, flow conditions and thermal-stress modeling are later
engineering extensions.

## 9. Understand the colors and numbers

Prediction and Reference use the same fixed **300–400 degrees C** range. This
prevents independent auto-scaling from making different temperatures look the
same. Absolute error has its own range, starting at zero.

Values outside the temperature range retain their actual numbers and use
distinct under/over-range colors. The export does not clip a bad prediction
into the expected physical range. The legend and mesh use the same color
mapping, with conversion between Three.js's linear working colors and sRGB
display colors.

Day 5's recorded **test errors** describe the original test split. The current
**slice errors** describe only the displayed regular grid. These are different
evaluation sets and should be labeled separately in documentation.

## 10. Use the viewer inside your existing Vite React app

The standalone app makes Day 6 runnable without needing the exact structure of
your existing frontend. To embed its reusable panel:

1. Copy the packaged `src` files except `main.jsx` into a new folder such as
   `YOUR_EXISTING_REACT_APP/src/aerotwin-day6`. Keep their relative imports.
2. Install the pinned Three.js dependency from that app's folder:

   ```powershell
   npm.cmd install three@0.188.0
   ```

3. Copy your exported JSON into that app's `public` folder.
4. Import the packaged App component under a different local name:

   ```jsx
   import AeroTwinThermalPanel from "./aerotwin-day6/App.jsx";
   ```

5. Add the component where the heatmap should appear in your existing JSX:

   ```jsx
   <AeroTwinThermalPanel dataUrl="/thermal_slice.json" />
   ```

Keep your existing application's other components and routes. If your app is
served under a non-root base URL, pass the corresponding asset URL or let the
packaged component use Vite's base setting. Exact integration may need an
adjustment to your current file structure; the existing `App.jsx` and
`package.json` provide the information needed for that edit.

## 11. Refresh the displayed snapshot later

For the default slice, rerun the exporter and copy the generated JSON to
`public` again. Refresh the browser or use its retry/reload control.

To inspect another time or slice manually, use optional arguments:

```powershell
python export_temperature.py --time 1.0 --z 0.5
```

This changes one exported snapshot. An interactive time slider and playback
are separate later features.

## 12. Evidence to keep for the Week 2 review

- Screenshot of the successful export message.
- Prediction, Reference and Absolute error views with their visible legends.
- One inspected point showing coordinate/value agreement with the JSON.
- The exported JSON, its summary, and the matching Day 4/5 reports.
- A short note that the current geometry is a synthetic unit cube and the
  dashboard reads an exported snapshot.

Once the rendering checks work, the remaining Week 2 task is to assemble the
review documentation with your actual training, audit and visualization results.

## 13. Verification performed before delivery

The exporter was executed against the earlier diagnostic checkpoint and its
matching audit report. The default 65 by 65 export produced 4,225 samples;
the center reference, asymmetric coordinate indices, temperature errors,
checkpoint identity and exact JSON round trip were checked.

A second display export at raw `t=10` verified the handling of temperatures
below 300 degrees C. The viewer's data checks accept raw time throughout
`[0,10]`, retain these out-of-range values, and reject malformed snapshots.
The palette's linear colors and sRGB legend values were checked against
Three.js. React markup rendered with numerical readouts matching both exports.
The packaged frontend passed `npm run build` with the pinned dependencies.

Full interactive WebGL verification could not be completed in the preparation
environment: the Chromium executable was unavailable and downloading the
browser runtime returned HTTP 403. Rotation, pointer selection, browser layout
and actual WebGL drawing therefore still need the browser checks in section 7
on your computer. The non-browser checks do not establish those results.

The verification checkpoint came from an earlier 125-step implementation test;
it is not your completed training run. Its prediction data and model are not
bundled in this package. Your dashboard will display the JSON exported from
your own checkpoint.

## Primary references

- Vite public assets: https://vite.dev/guide/assets.html#the-public-directory
- Vite 7 and Node requirements: https://v7.vite.dev/guide/
- Three.js BufferGeometry: https://threejs.org/docs/pages/BufferGeometry.html
- Three.js color-management explanation by a project maintainer:
  https://discourse.threejs.org/t/updates-to-color-management-in-three-js-r152/50791
