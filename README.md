# Ether Browser

**Ether Browser** is a free, open-source Windows SDR radio for RTL-SDR dongles. It is a
fully functioning software-defined radio that lives inside a fully functioning modern web
browser: normal websites open in Chromium tabs (QtWebEngine), and radio frequencies open
as native FM and AM SDR tabs in the same window.

- **Tune by typing an address** such as `rf.fm.97.9` or `rf.am.1090`.
- **Station Map and Hunt Mode:** scan hits are matched to FCC stations around your
  location and drawn on a map with distance and bearings; Hunt Mode lets you confirm or
  rule out which transmitter you are hearing.
- **Explore without a dongle:** Simulated RF (Demo) is the default source, so you can try
  the controls, spectrum, waterfall and Station Map before you have any hardware.
  Simulated RF has no audio.
- **Live FM and AM reception** with an RTL-SDR Blog V3 or V4 (WinUSB driver via Zadig and a
  user-supplied `rtlsdr.dll`; see [Live FM with an RTL-SDR](#live-fm-with-an-rtl-sdr-windows)).

Homepage, screenshots and download: https://discussionsnetwork.co/ether-browser.html

Source and Windows installer: https://github.com/matthew-c-devall/ether-browser-sdr

The name comes from "ether", the spelling Nikola Tesla used for the medium that early
radio pioneers imagined carrying signals through the air. Ether Browser is a radio app
for RTL-SDR receivers. It is not related to Ethereum or cryptocurrency.

License: [MIT](LICENSE). Copyright (c) 2026 Discussions LLC.

## Install on Windows

1. Download `EtherBrowser-Setup-3.11.0.exe` from the
   [releases page](https://github.com/matthew-c-devall/ether-browser-sdr/releases)
   and run it. It installs for your user account by default (no administrator needed);
   you can choose an all-users install in the setup wizard.
2. Start **Ether Browser** from the Start menu or desktop shortcut. On the first
   start, **SDR Setup** opens and checks for an RTL-SDR.
3. For live reception, install the WinUSB driver with Zadig (SDR Setup shows the
   steps) and get `rtlsdr.dll`. SDR Setup can download the official RTL-SDR Blog
   driver for you after you agree, check its SHA256, and save `x64\rtlsdr.dll` in
   `%LOCALAPPDATA%\Ether Browser\drivers`. You can also choose a copy you already
   have. `rtlsdr.dll` is not bundled with the installer. A copy you already put in a
   `drivers` folder next to `EtherBrowser.exe` (or next to the .exe itself) still
   works. See [Getting rtlsdr.dll](#getting-rtlsdrdll-windows) and
   [SDR Setup](#sdr-setup-v387).

The installed app keeps recordings, saved scans, the station history and the map cache in
`%LOCALAPPDATA%\Ether Browser`. Presets, settings and your saved location stay in
`~/.radio_browser/`, the same folder used when running from source.

## Radio addresses

Type an `rf.` address into the address bar to tune:

| Address | What it means |
| --- | --- |
| `rf.fm.97.9` | Commercial FM, 97.9 MHz |
| `rf.am.1090` | Commercial AM, 1090 kHz |
| `rf.ssb.14.250` | Shortwave SSB, 14.250 MHz (1.8 to 30 MHz, receive-only) |

Anything that doesn't start with `rf.` is treated as a website
(`example.com` becomes `https://example.com`) or, if it has spaces or no dot, as a search.

## v3.11.0

FT8 receive only: there is no transmit code in this build. FT8 receive has not been tested on real signals in the app yet.

* **FT8 receive:** `rf.ft8.<MHz> `opens an FT8 receive tab, for example `rf.ft8.14.074`. It receives USB at the dial frequency. Band buttons: 160 m 1.840, 80 m 3.573, 60 m 5.357, 40 m 7.074, 30 m 10.136, 20 m 14.074, 17 m 18.100, 15 m 21.074, 12 m 24.915, 10 m 28.074 and 6 m 50.313 MHz. The SSB tab has an FT8 button that opens the nearest FT8 dial.
* **Decoding:** each 15-second UTC slot is decoded in the background, so listening audio and the window keep running. The decoder audio is taken before the listening audio settings, so volume, filters and noise reduction do not change decoding.
* **Message list:** time (UTC or local), decoder score (not the FT8 SNR), time offset, audio frequency and message. CQ calls are highlighted. CQ only, Clear, a slot countdown and the number of decodes in the last slot are shown. Select a message to see a short explanation.
* **Map:** stations that sent a 4-character grid square are plotted at the centre of that square. Distances are approximate, in miles with km in brackets.
* **Log:** decodes are saved to a local log only if you tick "Save decodes to a log".
* **Decoder:** based on ft8_lib by Karlis Goba (MIT licence), included in `third_party/ft8_lib `with its licence. The Windows library is `modules/ft8/ebft8.dll`.
* **Contributor:** Thanks to [plyky](https://github.com/plyky) for [PR #2](https://github.com/matthew-c-devall/ether-browser-sdr/pull/2), which fixes SDRplay RSP1A streaming and gain, Airspy and Airspy HF+ audio, gain and stereo reception, and resampling, and makes error messages name the correct radio when a stream stops.

**SDR fixes contributed by plyky (PR #2):**

* **SDRplay RSP1A works (tried on a real RSP1A, Windows 11, API v3.15):** audio no longer
  cuts out about once a second, and the spectrum and SNR work. The SDRplay API hands over
  samples in 0.5 ms packets; they are now collected into the 68 ms blocks the engine expects.
* **Exact sample rate:** the RSP runs at 3.84 Msps and the SDRplay API decimates by 2 to
  1.92 Msps, so nothing has to be resampled in Python.
* **Gain controls the LNA too:** manual gain (0-48 dB) sets the LNA state and the IF gain
  together, and Auto also steps the LNA, so strong local stations no longer overload the
  tuner. AGC on/off and unplug detection now use the correct SDRplay API constants.
* Other RSP models use the gain tables from the SDRplay API specification but have not been
  tried on real hardware.
* **Airspy R2 tried on a real R2 (Windows 11, airspy.dll 1.0.10 and 1.0.12):** Auto gain now
  follows the signal instead of staying at one step, the manual gain slider covers all 22
  steps, the overload meter and Optimize Gain see an overloaded Airspy, and the radio stays
  listed while Ether Browser is using it.
* **Better resampling for Airspy, Airspy HF+ and HackRF:** one sample was lost at every block
  join, and strong stations near the edge of the captured band left ghosts elsewhere in it
  (about -20 dB, now -75 dB). HackRF has not been tried on real hardware.
* **Airspy HF+ tried on a real HF+ Discovery (Windows 11, airspyhf.dll 1.8.0):** FM is in
  stereo (it was always mono, because samples came in 4.5 ms blocks), the SNR is right (it read
  over 100 dB), and scans and Monitor allow for the 0.75 MHz the HF+ receives at a time.
  FM stations are tuned nearer the middle of it, so strong ones no longer lose their upper edge.
* **HF+ gain:** manual gain works on AM and shortwave. On FM the HF+ always sets its own gain,
  so the gain slider and Optimize Gain are now turned off there and say why. On AM, Optimize
  Gain waits for the radio to settle; before, it could pick the worst setting.
* **Unplug errors name the right radio:** unplugging an Airspy, for example, no longer says
  "RTL-SDR stopped streaming".
* **RTL-SDR Auto gain no longer overloads on FM (tried on a real RTL-SDR Blog V3 and V4):** the
  dongle's own Auto turned the gain up until strong stations overloaded it, which cost up to
  18 dB of SNR and often stereo. Ether Browser now sets the gain itself on FM, also in scans.
  On a V4 it does so on AM too: with a 570-foot loop, 910 kHz went from 18 to 36 dB SNR.
* **RTL-SDR Blog V3:** a manual gain is no longer lost in scans and Monitor. On AM the RF gain
  controls are turned off, because they do nothing with direct sampling. The V3 tried here did
  not receive AM stations; a V4 on the same PC did.
* **RF Gain in the Scan view works:** every setting except 0 dB was treated as Auto, on all SDRs.


## v3.10.0

Shortwave SSB has not been tested on real signals yet.

* **Shortwave SSB (receive-only):** `rf.ssb.<MHz>` opens a single-sideband tab for
  1.8 to 30 MHz, for example `rf.ssb.14.250`. It uses the same USB and LSB
  demodulators as the AM tab. Outside 1.8 to 30 MHz it shows the supported range.
  The Airspy R2 / Mini cannot tune below 24 MHz, and the tab says so.
* **Fine tuning:** 10 Hz steps end to end. Step choices are 10 Hz, 100 Hz, 1 kHz and
  5 kHz, with the mouse wheel, arrow keys and click-to-tune on the waterfall.
  Small moves shift the signal in software, so the dongle is not retuned each time.
* **Ham band buttons:** 160, 80, 60, 40, 20, 17, 15, 12 and 10 m. Each goes to a US
  voice frequency and picks the sideband: LSB on 160, 80 and 40 m, USB on 60 m and
  on 20 m and up. Typing a frequency in or near a band picks the same sideband.
  The USB / LSB switch overrides it. 30 m is left out because it has no voice.
* **SSB sound:** 2.7 kHz voice filter (1.8, 2.1, 2.4, 2.7 or 3.0 kHz), low cut at
  250 Hz, and a speech automatic gain that attacks fast, holds through short pauses
  and decays slowly. Controls that need a carrier (SAM, Anti-Fade) are hidden.
* **Demo mode:** with no radio, a simulated SSB signal is shown and labelled as simulated.

## v3.9.0

* **SDR Setup device list:** each supported SDR shows its current status after its name.
  The list updates when you click **Retry** and after a driver is installed.
* **Experimental warning:** the warning now names the selected SDR and says, in plain
  words, that it hasn't been tried with that real device yet.

## v3.8.9

* **First-run window visibility fix (Windows):** startup SDR Setup waits until the main
  window has been exposed and painted (with a safe fallback timer), and after the dialog
  closes—by any choice or closing the window—Ether Browser ensures the main window is
  shown, repainted, raised, and active without un-maximizing it.

* **Multi-SDR support (experimental, untested on real hardware):** SDR Setup and the live
  engine now support **Airspy R2 / Mini**, **Airspy HF+ (Dual Port / Discovery)**,
  **HackRF One**, and **SDRplay (RSP1 / RSP1A / RSP1B / RSP2 / RSPduo / RSPdx)** via
  direct `ctypes` bindings (`modules/sdr_backends.py`). Direct `ctypes` was chosen over
  SoapySDR because `pothosware/SoapySDR` publishes no official Windows binaries or Python
  3.13 wheels, whereas direct `ctypes` requires zero extra Python packages and matches
  Ether Browser's existing `rtlsdr.dll` design.
* **Honest hardware differences:** every non-RTL backend is labeled **experimental
  (untested on real hardware)**, handles its native sample format (`float32` I/Q for
  Airspy / Airspy HF+, signed `int8` I/Q for HackRF, split `int16` I/Q for SDRplay),
  resamples its native sample rate to 1.92 Msps (`StreamingResampler`) for FM/AM
  reception, waterfall, monitor, scans, and recording, enforces real tuning range limits
  (for example, Airspy R2/Mini starts at 24 MHz and HackRF One starts at 1 MHz), and
  disables or explains controls that do not apply (such as ppm or bias-tee).
* **Official driver sources & licenses (never bundled):**
  * **RTL-SDR Blog V1.4.1** (`rtlsdr.dll`, GPL-2.0): one-click verified download with
    pinned SHA256 (`33d843f872ff317a43cb95300d011aa44a78ca9cfc1578f40a9b91fa90b88ea5`).
  * **Airspy R2 / Mini v1.0.10** (`airspy.dll`, BSD-3-Clause `libairspy`; official zip
    bundles LGPL-2.1 `libusb-1.0.dll` and `pthreadVC2.dll`): one-click verified download
    from `https://github.com/airspy/airspyone_host/releases/download/v1.0.10/airspy_host_tools_win32_x86_x64_v1_0_10.zip`
    with pinned SHA256 (`fcf1f0e10a8377a342162d0e7e929c1221b013573f80205544d681e1f9d4a551`),
    saved into `%LOCALAPPDATA%\Ether Browser\drivers\airspy`.
  * **Airspy HF+** (`airspyhf.dll`, BSD-3-Clause): no standalone Windows DLL zip on GitHub
    Releases; SDR Setup links to `https://github.com/airspy/airspyhf` and
    `https://airspy.com/download/` and lets you choose an existing 64-bit `airspyhf.dll`.
  * **HackRF One** (`hackrf.dll`, GPL-2.0): no standalone Windows DLL zip on GitHub
    Releases; SDR Setup links to `https://github.com/greatscottgadgets/hackrf/releases`
    and the official Windows install docs (Radioconda) and lets you choose an existing
    64-bit `hackrf.dll`.
  * **SDRplay RSP family** (`sdrplay_api.dll`, proprietary SDRplay Hardware API v3):
    never auto-downloaded; SDR Setup opens `https://www.sdrplay.com/api/` and auto-checks
    `C:\Program Files\SDRplay\API\x64\sdrplay_api.dll` (or lets you choose it).
* **Other common SDRs listed honestly:** PlutoSDR, LimeSDR, USRP, BladeRF, and FUNcube
  Dongle appear in SDR Setup with links to their official maker pages and a clear
  **Not supported yet** state.
* **RTL-SDR stays the default:** when several SDRs are ready, RTL-SDR remains the default
  unless you pick another device in SDR Setup; your choice is remembered in `settings.json`.
* **Fallback DLL loading fix:** if an earlier-found `rtlsdr.dll` (or other SDR DLL) fails
  to load, Ether Browser now tries every later candidate copy—including the per-user
  downloaded copy—and reports which file was loaded and which earlier copies were skipped.

## v3.8.7

* **SDR Setup:** a device setup screen opens on the first start, and later whenever no
  working SDR is found (unless you chose Demo). Open it again any time with the
  **SDR Setup** toolbar button or Ctrl+Shift+D.
* **Clear states:** Driver file missing; Driver file found but won't load; No SDR
  detected; SDR detected but can't be opened (WinUSB not installed, or another program
  is using it); Ready. When no SDR works, a radio tab says in the status bar that it is
  using Simulated RF (Demo). Demo is only used as a labeled choice.
* **Driver download:** **Download official driver...** asks first, then downloads the
  RTL-SDR Blog `Release.zip` V1.4.1 from
  https://github.com/rtlsdrblog/rtl-sdr-blog/releases/download/V1.4.1/Release.zip,
  checks the pinned SHA256 of the zip
  (`33d843f872ff317a43cb95300d011aa44a78ca9cfc1578f40a9b91fa90b88ea5`) and of the
  `x64\rtlsdr.dll` inside it, checks the archive for unsafe paths, and saves only
  `x64\rtlsdr.dll` to `%LOCALAPPDATA%\Ether Browser\drivers`. The installed app and
  the project copy both look there. Offline, interrupted and checksum failures are
  reported and nothing is installed. **Choose existing rtlsdr.dll or Release.zip...**
  copies a driver you already have (a zip must match the pinned SHA256; a DLL must be
  64-bit).
* **License:** the RTL-SDR Blog driver (rtl-sdr-blog) is GPL-2.0. SDR Setup shows the
  source and license. The driver is still never bundled or committed.
* **Zadig steps** for WinUSB are shown in SDR Setup, with a link to
  https://zadig.akeo.ie/ and a warning to pick **Bulk-In, Interface (Interface 0)**.
* **Retry** checks again without restarting the app. When the SDR becomes ready and you
  click **Use this SDR**, open radio tabs switch from Demo to the RTL-SDR.
* The driver search also checks a `drivers\x64` folder, in case the release zip was
  extracted there as-is.
* Device layer (`modules/sdr_devices.py`): each SDR type is a backend with the same
  states, so other SDRs can be added later.

## SDR Setup (v3.8.7)

1. Start Ether Browser. SDR Setup opens on the first start. Later, click **SDR Setup**
   in the toolbar (or press Ctrl+Shift+D).
2. Pick your device in the list (RTL-SDR for now) and read the state.
3. **Driver file missing:** click **Download official driver...** and answer **Yes**, or
   click **Choose existing rtlsdr.dll or Release.zip...**.
4. **SDR detected but can't be opened**, or the dongle is plugged in but not detected:
   follow the Zadig steps in the window, then click **Retry**.
5. When it says **Ready**, click **Use this SDR**. To explore without an SDR, click
   **Use Simulated RF (Demo)**.

## v3.8.6

* **RF Gain:** Auto box, slider and type-in dB box (snaps to real tuner steps), with a **CLIP** (over 1 %) /
  **OVERLOAD** (over 5 %) badge. Both sit with Optimize Gain on a new AM reception row.
* **AM presets:** one-click **Local Hi-Fi** and **AM DX Voice**; 4.5 kHz IF BW button.
* **Anti-Fade:** synchronous detection that blends LSB/USB toward the cleaner sideband and gently smooths
  deep fades. The label shows LSB / DSB / USB (`~` = smoothing). It overrides AM/SAM/SAM-USB/SAM-LSB;
  plain USB/LSB are untouched.
* **Recording log:** SNR on every change line, a follow-up 3 s later, a 2 s SNR trace and min/max/avg.
* **Long-distance lookup:** a 4500 km FCC AM list, downloaded once to `map_cache/`. Local stations keep
  priority; a far match shows as `KSL?` until confirmed.
* **Station Hunt Mode:** select a row and click **Hunt Mode** (or right-click it; in Scan view right-click >
  Hunt on Station Map). Confirm Match or Rule Out; right-click a pin to rule it out or restore it.
* **Compare to / Δ dB:** in Scan view and Station Map. Click the column to sort by biggest improvement.
* **Station History:** in the map's Show list. Tune restores that station's last-used settings.
* **Replay 5s / Loop**, draggable Low-cut and High-cut on the audio waterfall (right-click a line = off),
  shorter saved-file text, wider Thresh box.

## v3.8.5

* **Free-form passband:** drag an edge to any width. AM 1.0-12.0 kHz, FM in 0.1 kHz steps. The 3/5/8/10 kHz
  AM buttons are still quick presets; other widths show as "Custom (4.2 kHz)".
* **Scan Threshold on the Station Map,** synced with the Scan view.
* **Monitor view plays AM:** AM tiles are demodulated with their AM tab's settings and show a real SNR.
* **AM RF Gain:** Auto or any hardware step, beside Optimize Gain.
* **AM audio controls:** Bass / Mid / Treble, Low-cut and High-cut in AM Audio Settings. Low-cut "Off" still
  removes rumble below 80 Hz (the carrier filter).

## v3.8.4

* **Recording settings log:** every FM, AM and Monitor recording writes `<name>_settings.txt` beside it: all
  settings at the start, a timestamped line for each change, and the duration, final SNR and stop reason.
* **RF zoom:** `-` / `+` / `Reset` above the waterfall, or Ctrl+wheel (1x to 16x, centred on the station).
* **Side-by-side audio:** the button above the waterfall adds an audio spectrum and waterfall (0-5 kHz AM,
  0-16 kHz FM). Click = manual notch, right-click = clear, drag the dashed line = high-cut (far right = off).
* **AM waterfall controls:** drag a passband edge for 3/5/8/10 kHz IF BW. Right-click or Shift+click above /
  below the carrier for SAM-USB / SAM-LSB (again for SAM), or click the DSB/USB/LSB badge.
* **Station Map:** moving your pin within 20 km reuses the cached FCC list and recomputes distances and
  bearings. Refresh FCC still forces a new download.

## Setup on Windows (PowerShell)

Open PowerShell in this folder and run these one at a time:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Run the tests:

```powershell
python -m unittest
```

If PowerShell refuses to run `Activate.ps1`, you can skip activation and call the
virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## Project layout

| File | Purpose |
| --- | --- |
| `main.py` | Entry point: starts the Qt application and main window |
| `browser.py` | Main window: toolbar, address bar, tabs, back/forward history, web and radio tab switching |
| `rf_router.py` | Parses `rf.<mode>.<frequency>` addresses and normalizes web addresses; mode registry `MODE_SPECS` |
| `modules/base.py` | `RadioTabWidget` base class and module registry (`register_module`, `create_radio_tab`) |
| `modules/fm_tab.py` | The `rf.fm` tab: tuner header, signal and audio strip, presets bar, RDS slot |
| `modules/waterfall.py` | QPainter spectrum + click-to-tune scrolling waterfall, and `SimulatedFmSource` |
| `modules/presets.py` | JSON preset store (`~/.radio_browser/presets.json`) |
| `modules/fm_utils.py` | FM band limits, stepping, snapping, S-meter text |
| `modules/rtlsdr_source.py` | Our ctypes wrapper for librtlsdr (`rtlsdr.dll`): find, load, open, tune, gains, read |
| `modules/rtlsdr_worker.py` | QThread that reads the dongle and runs the live pipeline |
| `modules/fm_reception.py` | v3.5 reception helpers: filter edges, stereo blend, CMA multipath equalizer, gain optimizer sweep, ppm estimate |
| `modules/static_detect.py` | v3.5 static detection: flags neighbours, splatter, spurs, impulse noise and raised floor; "Fit edges" |
| `modules/radio_settings.py` | v3.5 Radio settings dialog: filter edges, gain optimizer, ppm, bias-tee |
| `modules/live_fm.py` | I/Q block to spectrum frame, SNR, and audio |
| `modules/wbfm.py` | Wideband FM demodulator (mono and stereo, de-emphasis) plus a test-signal generator |
| `modules/dsp.py` | Stateful numpy DSP blocks (mixer, decimating FIR, one-pole IIR, discriminator) |
| `modules/audio_out.py` | QAudioSink audio output (pull mode, in its own thread) with volume and mute |
| `modules/audio_ring.py` | Thread-safe jitter buffer: prebuffer, underrun recovery, clock-drift trim |
| `modules/settings.py` | Tiny settings file (`~/.radio_browser/settings.json`): channel bandwidth, audio presets |
| `modules/spectrum.py` | Pure numpy spectrum helpers, the simulated FM band and its simulated RDS |
| `modules/rds.py` | RDS decoder (57 kHz BPSK, block sync, error correction, PI/PS/RadioText/PTY/TP/TA/clock) plus an RDS encoder for tests and the simulator |
| `modules/multichannel.py` | Shared-dongle capture window: where to park the dongle, in-range checks, activity detector, audio mixer, channelizer |
| `modules/monitor.py` | Monitor view: tiles, activity glow, squelch slider, simulated and live engines |
| `modules/monitor_worker.py` | QThread for the live monitor: one dongle parked on the unmuted station, every in-window channel in parallel |
| `modules/spectrum_bar.py` | RF spectrum bar across the top of the monitor view (log scale 0.5 MHz to 1.8 GHz, bands, markers, capture window, zoom and pan) |
| `modules/audio_fx.py` | Post-demod audio chain: EQ, shelves, loudness, limiter, noise reduction, blanker, filters, notch, AGC, squelch, stereo blend |
| `modules/audio_settings.py` | Audio Settings dialog and saved audio presets |
| `platform_fixes.py` | Windows QtWebEngine `--disable-gpu` workaround, applied before Qt loads |
| `modules/generic_tab.py` | Fallback tab for valid `rf.` modes whose module isn't built yet |
| `modules/__init__.py` | Imports built-in modules so they register themselves |
| `tests/` | Router, presets, FM tab, waterfall, DSP/demodulator, ctypes wrapper (DLL mocked), live tab (fake dongle), audio ring and pull-mode sink, USB reader and engine, draggable passband, throughput benchmark, GPU flag, browser smoke, RDS, monitor view and worker, tuning keys and wheel, and audio chain tests |

## The FM tab (`rf.fm.97.9`)

1. **Tuner header:** big frequency readout, -0.2 / +0.2 MHz steps (88.1 to 107.9 MHz), Start radio/Stop radio, Mute, Radio... (v3.5), and a source selector.
2. **Spectrum and waterfall:** a view around the tuned frequency with the channel passband highlighted. Click anywhere to tune to the nearest 0.1 MHz. The address bar and tab title follow. **Drag either passband edge** to change the channel bandwidth (see below).
3. **Signal and audio strip:** SNR / S-meter, MONO or STEREO badge, volume, and RF gain (Auto, or a manual 0 to 49.6 dB slider).
4. **Presets:** one-click buttons, `+ Save Preset` for the current frequency, right-click a preset to remove it. Presets are stored in `~/.radio_browser/presets.json` (set `RADIO_BROWSER_PRESETS` to use another file).
5. **RDS slot:** shows "Waiting for RDS decoder (Module #6)" until the decoder calls `update_rds(ps, radio_text, song)`.

The default source is **Simulated RF (Demo)**, with fake stations at 97.9, 98.9, 102.3, 95.7, 100.5 and a few weaker ones. Choosing **RTL-SDR (Live)** uses a real dongle (see the next section). Simulated RF has no audio.

## Live FM with an RTL-SDR (Windows)

The FM tab can run on a real RTL-SDR. Choose **RTL-SDR (Live)** in the Source menu. The app talks to the dongle through `rtlsdr.dll` using its own small ctypes wrapper (`modules/rtlsdr_source.py`). It doesn't need pyrtlsdr, SDR#, or GNU Radio.

You need two things:

1. **The WinUSB driver** for the dongle, installed with Zadig. In Device Manager the dongle should show up as **Bulk-In, Interface** under Universal Serial Bus devices.
2. **`rtlsdr.dll` from the RTL-SDR Blog driver release.** It works with both the RTL-SDR Blog V3 and V4. The DLL is not included in this project; download it yourself as shown below.

### Getting rtlsdr.dll (Windows)

Use the official RTL-SDR Blog release on GitHub:

- **Release page:** https://github.com/rtlsdrblog/rtl-sdr-blog/releases/tag/V1.4.1 ("RTL-SDR-BLOG Windows Release V1.4.1")
- **File to download:** `Release.zip` from https://github.com/rtlsdrblog/rtl-sdr-blog/releases/download/V1.4.1/Release.zip
- **What to copy:** only `x64\rtlsdr.dll` from the zip, into this project's `drivers` folder (for the installed app, a `drivers` folder next to `EtherBrowser.exe`).

In V1.4.1, libusb is built into `rtlsdr.dll`, so there is no separate `libusb-1.0.dll` or `pthreadVC2.dll` to copy. The DLL only needs Windows system files that come with Windows 10 and 11. Use the `x64` folder, not `x86`, because Python is 64-bit. (If you use an older release such as V1.3.x, copy `libusb-1.0.dll` and `pthreadVC2.dll` from the same folder too; the app finds them next to `rtlsdr.dll`.)

Run these one at a time in PowerShell:

```powershell
cd ether-browser-sdr
New-Item -ItemType Directory -Force drivers
Invoke-WebRequest -Uri https://github.com/rtlsdrblog/rtl-sdr-blog/releases/download/V1.4.1/Release.zip -OutFile $env:TEMP\rtlsdrblog-Release.zip
Get-FileHash $env:TEMP\rtlsdrblog-Release.zip -Algorithm SHA256
Expand-Archive -Path $env:TEMP\rtlsdrblog-Release.zip -DestinationPath $env:TEMP\rtlsdrblog -Force
Copy-Item $env:TEMP\rtlsdrblog\x64\rtlsdr.dll drivers\
Unblock-File drivers\rtlsdr.dll
```

When this README was written (Dec 13, 2026), the SHA256 of that `Release.zip` was
`33d843f872ff317a43cb95300d011aa44a78ca9cfc1578f40a9b91fa90b88ea5`.

The app looks for the DLL in this order:

1. The full path in the `RADIO_BROWSER_RTLSDR_DLL` environment variable, if it's set
2. Next to `main.py`
3. The `drivers` folder, then `drivers\x64` (v3.8.7)
4. For the installed app: next to `EtherBrowser.exe`, then its `drivers` and `drivers\x64` folders
5. The per-user driver folder used by SDR Setup (v3.8.7): `%LOCALAPPDATA%\Ether Browser\drivers`
   on Windows, or `~/.local/share/Ether Browser/drivers` elsewhere
6. Every folder on `PATH`

`.gitignore` skips DLLs, so the file never gets committed.

### How the live receiver works

1. The dongle runs at 1.92 Msps and is tuned 250 kHz below the station, so its DC spike stays out of the channel.
2. A USB reader thread streams 256 KiB chunks (about 68 ms) from the dongle into a small queue. It uses the DLL's asynchronous read (`rtlsdr_read_async`) when available, so no samples are lost while the previous chunk is processed, and falls back to `rtlsdr_read_sync` in a thread otherwise. A separate DSP thread processes the chunks in numpy (`modules/wbfm.py` and `modules/dsp.py`):
   1. Shift the station down to 0 Hz.
   2. Lowpass and decimate to 240 kHz.
   3. Polar discriminator (the FM demodulator).
   4. Stereo decode from the 19 kHz pilot and the 38 kHz L-R subcarrier.
   5. 15 kHz lowpass and decimate to 48 kHz.
   6. 75 µs de-emphasis (the US standard).
3. The STEREO/MONO badge follows the real 19 kHz pilot.
4. Audio goes straight from the DSP thread into a 500 ms jitter buffer and is pulled by QtMultimedia (48 kHz, 16-bit stereo) from its own audio thread, so a busy window can't make it stutter. Playback starts after 250 ms is buffered; if it ever runs dry it re-buffers instead of stuttering. Volume and Mute apply at the sound card end, so they respond instantly. A tiny rate trim (at most 0.3 %) keeps the buffer level steady despite the dongle and sound card clocks differing.
5. RF gain **Auto** uses the tuner's AGC. Manual gain snaps to the nearest gain the tuner supports, and the label shows that value.
6. The spectrum shows ±0.7 MHz around the station in live mode (±1.0 MHz in Simulated RF). It is auto-leveled, so the noise floor stays at the same height. It is drawn at most 12 times a second, and a frame is skipped if the window is still busy with the last one. Audio never waits for the display.
7. If the DLL or the dongle is missing, the tab says so. You can switch back to **Simulated RF (Demo)** at any time; it stays the default.

### Channel bandwidth (draggable passband)

The two vertical lines either side of the tuned frequency, with the label "250 kHz WBFM", are handles:

1. **Drag either edge** to change the bandwidth. It stays centered on the tuned frequency, snaps to 5 kHz, and is limited to 50 to 300 kHz. **Shift+drag** moves one edge only (v3.5). The cursor turns into a resize arrow when you hover over an edge, and the label updates as you drag.
2. **Double-click inside the passband** to reset it to the default, 250 kHz since v3.5 (it was 200 kHz).
3. In live mode the receiver's channel filter (the lowpass in front of the FM discriminator) follows the width, with no restart. Narrower widths cut adjacent-channel noise; the filter cutoff is 60 % of the width. Since v3.5 the FM tab filters at a 480 kHz rate (decimate by 4, then the MPX by 2), so the cutoff can reach 180 kHz and a strong station's outer FM sidebands are no longer cut off (they were at 200 kHz, which put "hash" into the stereo channel). The monitor view keeps the cheaper 240 kHz path (cutoff capped at 120 kHz).
4. **Below about 120 kHz stereo is lost.** The tab switches to mono (the label says "(mono)") because the 38 kHz stereo subcarrier no longer fits. Audio gets duller as the channel gets narrower.
5. Simulated RF uses the width for the display and the SNR meter only.
6. If you never changed the width, v3.5 moves the old 200 kHz default to 250 kHz once. A width you set in v3.5 is kept.
7. The last width is remembered in `~/.radio_browser/settings.json` (next to the presets; set `RADIO_BROWSER_SETTINGS` to use another file).

### If the audio still cuts out: diagnostics

Press **Diag** in the tab header (or set `RADIO_BROWSER_DIAG=1`) to show a line like:

```
Audio buffer 238 ms | underruns 0 (silence 0 ms, overrun 0 ms) | drift trim +35 ppm | DSP 3.1 ms/chunk (peak 6.4) of 68 ms budget = 22x real time, late 0 | USB async, dropped 0 | display 118 frames sent, 3 skipped, paint 9 ms
```

1. **Audio buffer** should hover around 200 to 300 ms. If it keeps hitting 0, the audio isn't being produced fast enough.
2. **underruns** counts times the buffer ran dry. **silence** is how much silence was played because of it.
3. **DSP ... x real time** should be well above 4x. Under 2x means the CPU can't keep up; try the settings below.
4. **USB dropped** counts chunks discarded because the DSP fell behind (should stay 0).
5. **paint** is how long the spectrum/waterfall takes to draw. If it is over 30 ms the tab turns off antialiasing and smoothing by itself ("light gfx").

Settings (PowerShell, one per line, before starting the app):

```powershell
$env:RADIO_BROWSER_DISPLAY_FPS = "6"
$env:RADIO_BROWSER_LIGHT_GFX = "1"
$env:RADIO_BROWSER_RTL_READ = "sync"
$env:RADIO_BROWSER_DIAG = "1"
```

1. `RADIO_BROWSER_DISPLAY_FPS`: spectrum/waterfall frames per second in live mode (default 12, range 1 to 60). Lower it if the window is sluggish.
2. `RADIO_BROWSER_LIGHT_GFX=1`: draw the spectrum without antialiasing or smoothing from the start.
3. `RADIO_BROWSER_RTL_READ=sync`: skip the asynchronous USB read and use the plain read loop (only if the async read misbehaves on your driver).
4. `RADIO_BROWSER_DIAG=1`: show the diagnostics line from the start.

### Troubleshooting

1. **"rtlsdr.dll not found":** copy `x64\rtlsdr.dll` into `drivers` (see above).
2. **"Couldn't load rtlsdr.dll ... 64-bit":** you copied the `x86` DLL. Use the `x64` one.
3. **"Couldn't open the RTL-SDR (error -3)":** another program (SDR#, SDR++, rtl_fm) is using the dongle, or the WinUSB driver isn't installed. Close the other program, or re-run Zadig.
4. **Blank browser window:** `main.py` already adds `--disable-gpu` to `QTWEBENGINE_CHROMIUM_FLAGS` on Windows. It keeps any flags you already set. Set `RADIO_BROWSER_ENABLE_GPU=1` to turn this off.

## Using the browser

1. Type `rf.fm.97.9` and press Enter: the current tab becomes an FM radio tab.
2. Type another FM frequency, such as `rf.fm.102.3`: the same FM tab re-tunes.
3. Type a website, such as `example.com`: the tab switches back to a normal web page.
4. Use the `+` button right after the last tab (or Ctrl+T) for a new tab, Ctrl+L to jump to the address bar, and Ctrl+W to close a tab.
5. Back and Forward move through each tab's history, including between web pages and radio frequencies.

### Keyboard and mouse shortcuts

| Shortcut | What it does |
| --- | --- |
| Ctrl+T or the `+` after the last tab | New tab |
| Ctrl+W | Close the tab |
| Ctrl+L | Jump to the address bar |
| Ctrl+M, the Monitor button after the `+`, or the toolbar Monitor button | Switch between tabs and the monitor view |
| Left / Right arrow (FM tab) | Tune down / up 0.2 MHz (stops at 88.1 and 107.9) |
| Shift + mouse wheel (FM tab) | Tune 0.2 MHz per notch. Without Shift, the wheel does nothing to tuning |

The arrows are left alone while you type in the address bar or any text box. Click the waterfall to give it keyboard focus (a thin outline appears). With a dongle, fast tuning is throttled to one retune every 150 ms, and it always lands on the last frequency.

### One dongle, one live tuning (tabs)

An RTL-SDR can only listen to one place at a time, so the selected radio tab owns the dongle and the speakers.

1. Select a radio tab and it goes live (retunes to its own frequency and bandwidth, starts its own audio and audio settings). Every other radio tab shows "Paused: another tab is using the radio" and goes quiet.
2. A new radio tab goes live right away when a dongle is plugged in. Without a dongle, tabs use the simulated band.
3. Selecting a web or Home tab doesn't take the radio away, so the station keeps playing while you browse.
4. To force the simulator for every tab, set the environment variable `RADIO_BROWSER_SOURCE` to `sim`.

### Monitor view (Ctrl+M or the Monitor button)

Click the blue Monitor button right after the `+` (or press Ctrl+M). Click Back to tabs (or Ctrl+M again) to return.

1. Every open tab becomes a tile. Web tiles show the page title and address. Radio tiles show frequency, mode, station name (from RDS) and a signal bar.
2. A tile glows softly when its signal passes the squelch slider at the top (with 3 dB of hysteresis and a 1.2 s hold, so it doesn't flicker), then fades out. The slider only controls the glow, not the audio.
3. Each radio tile has its own mute button. The tile for the tab you came from starts unmuted (so you hear it immediately), and the others start muted. Unmuted channels are mixed together with a limiter, so they never clip.
4. Click a tile's title strip or its expand button to go back to that tab.
5. Source: with a dongle plugged in, the monitor starts live (`RTL-SDR (Live, shared)`) and plays audio. Without one it uses "Simulated RF (Demo)", which has no sound but includes a fake repeater at 89.5 MHz that keys up every few seconds. If you pick the simulator yourself, the monitor keeps using it for the rest of the session.
6. One dongle serves every tile, and it stays parked on the unmuted station (no scanning). Its capture window is about 1.6 MHz wide and is placed to include as many of the other monitored stations as possible. Tiles inside the window show activity and glow, and can be unmuted to play together with the parked station. Tiles outside it are dimmed, say "Out of range", never glow and have no signal bar.
7. Unmuting an out-of-range tile moves the window to that station. Any tile that ends up outside the new window is muted. If you mute every tile, the dongle stays where it is (silence), and in-window tiles still glow.
8. Tile status reads "Playing", "Muted · in range" or "Out of range".

### RF spectrum bar

The bar across the top of the monitor view shows 0.5 MHz to 1.8 GHz on a logarithmic scale, so the low bands (AM broadcast, HF ham bands) stay readable. Major allocations are shaded and labeled (AM broadcast, the HF ham bands, CB, 6m, FM broadcast, airband, 2m, NOAA weather, 1.25m, 70cm, 33cm, 23cm). Each monitored station has a marker with its frequency and RDS name, and the dongle's capture window is shaded green.

1. Zoom with the − and + buttons or Ctrl+wheel. Zooming keeps the frequency under the mouse pointer in place, down to about a 100 kHz span.
2. Pan with the plain wheel, by dragging the bar, or with the scrollbar under it.
3. "Full range" (or double-clicking the bar) zooms back out. "Capture window" zooms to the shaded window.
4. Clicking a marker only highlights that station's tile. The bar never changes tuning or audio.
9. While the monitor view is open, the radio tabs pause so the dongle is free. When you go back, the selected tab resumes.
10. The per-tab audio settings (EQ, noise reduction, ...) apply to the tab view only. The monitor plays plain demodulated audio.

### RDS (station name and song text)

FM tabs decode RDS. The station name (PS) appears large in the RDS card and in the tab title (for example `97.9 · XFM`). RadioText appears under it. PI, program type (US RBDS names), TP/TA, clock time and a sync/quality indicator appear on the small line. The simulator broadcasts RDS for its preset stations, so you can see it without a dongle.

### Audio settings

Open them with the Audio button on an FM tab or the Audio button in the toolbar. Settings are per tab. Named profiles and custom EQ presets are saved to `~/.radio_browser/settings.json`, and the last settings you used become the default for new tabs.

1. Music: 10-band EQ (31 Hz to 16 kHz, plus or minus 12 dB) with Flat, Bass Boost, Vocal, Rock, Classical and your own presets; bass and treble; balance; stereo width (0 to 200%); loudness (adds bass and treble at low volume); compressor and soft limiter.
2. Weak signal: spectral noise reduction (learns the noise floor; strength slider), noise blanker, voice bandpass (300 to 2700 Hz by default), auto-notch for steady tones, AGC (fast, medium, slow), SNR squelch, CW peak filter (400 to 1000 Hz center, 50 to 500 Hz wide), and weak-FM stereo blend (fades toward mono as the signal gets weak).
3. Built-in profiles: Music, Weak-signal voice, CW and Flat/Off. "Bypass all" turns the whole chain off.

## Recording and IQ replay (v3.4)

Files go to a `recordings` folder inside the project folder (created the first time you record). Set the environment variable `RADIO_BROWSER_RECORDINGS` to use a different folder.

### Where the buttons are

1. FM tab: a second row under Start/Mute has the red **Record** button, the **Audio (WAV)** and **Record IQ** tick boxes, a live status (elapsed time and file sizes) and **Open IQ file...**.
2. Monitor view: **Record** at the right end of the header, with elapsed time and size next to it. It records what is playing: the mix of the unmuted tiles.
3. Recording needs a live source (RTL-SDR or an IQ file). On Simulated RF there is nothing real to record, and the tab says so.

### File names

1. Audio: `2026-12-15_1630_fm_98.5MHz.wav` (date, time, mode, frequency). 48 kHz, 16-bit, stereo. Monitor recordings are `..._monitor_97.9MHz+98.5MHz.wav` (the stations playing when you pressed Record). A `_2`, `_3` suffix is added if a name is taken.
2. IQ: the same name with `.cu8` plus a `.json` sidecar with the same base name. `.cu8` is the raw unsigned 8-bit I/Q the dongle sends: interleaved I, Q bytes, sample = (byte - 127.5) / 127.5, 1.92 Msps.
3. The sidecar has: center_freq_hz (the dongle's real center), sample_rate_hz, station_freq_hz, gain_auto, gain_db (plus gain_changes if you moved the gain), bandwidth_hz, mode, device, start_time and end_time (local time with offset), bytes, samples, duration_s, dropped_chunks, app_version, and complete (false until the recording is closed properly).

### How it behaves

1. Audio is saved after the audio settings chain and before volume and mute, so muting the tab does not pause the recording.
2. IQ is tapped from the USB reader before the demodulator, so a busy computer can't put gaps in it. At 1.92 Msps it is **about 14 GB per hour** (3.84 MB per second). The tab shows a warning when Record IQ is ticked, and shows the live size while recording. It refuses to start with less than 1 GB free and stops itself below 300 MB.
3. All writing is done by background threads. If the disk can't keep up, chunks are dropped and counted (shown on screen and in the sidecar) instead of stalling the audio.
4. The WAV header is refreshed about once a second, and the IQ sidecar is written at the start and every 10 seconds, so a crash leaves usable files.
5. Recording stops cleanly (files closed and finalized) when you retune to a different frequency, press Stop radio, switch tabs (another tab takes the dongle), close the tab, leave the monitor view, or close the app.

### Replaying an IQ recording

1. Choose "IQ file replay (.cu8)..." in the Source box, or press **Open IQ file...**, and pick a `.cu8` (its `.json` sidecar is used if it is next to it).
2. The tab tunes to the recorded station and plays it through the same demodulator, waterfall, RDS and audio chain as live. No dongle is needed, and other tabs are paused like any live tab.
3. The file loops at the end and plays in real time. You can tune inside the recorded span (about 1.9 MHz wide) and the signal moves as it would on the radio.
4. Only 1.92 Msps files are supported. Without a sidecar the file plays as if it were tuned to wherever the tab is tuned.
5. You can press Record on a replaying tab to save its audio (IQ recording is off there, since the source already is IQ).

## v3.7.0: Station Map (Visual Station Identifier)

Click **Map** next to Monitor and Scan, or press `Ctrl+Shift+M`.

- **Your location.** No location is built in. The first time you open Map, it asks for a US ZIP code, City/State, or `lat, lon`, or you can click **Auto-detect location** (it only looks up your approximate location when you click it). You are then asked whether to save it as your default or use it just for this session. **Change Location**, or **Set on Map** followed by a click on the map, changes it at any time. A saved default is kept in `~/.radio_browser/map_location.json` (override with `RADIO_BROWSER_LOCATION`).
- **FCC station data.** Known FM transmitters around your location come from the FCC FM Query and are cached in `map_cache/` (override with `RADIO_BROWSER_MAP_CACHE`), so the map works offline after the first download. **Refresh FCC Data** downloads it again. If the download fails, the cached copy is used.
- **Map.** Dark online map tiles, with an automatic offline fallback that draws range rings (miles) and compass directions, so the map is never blank. Drag to pan and scroll to zoom. Pins are coloured by status: Strong, Good, Weak, Marginal, Heard previously, Unheard nearby. Click a pin for call sign, frequency, city/state, distance, bearing, ERP, HAAT, class, RDS, scan SNR and quality, with **Tune** and **+ Preset** buttons.
- **Scans.** The **Scan** picker lists saved scans (latest first). Scan hits are matched to FCC transmitters by frequency and, when RDS PI was decoded, by the PI code calculated from the call sign. Matched stations are added to the station history in `history/station_history.json` (override with `RADIO_BROWSER_HISTORY`).
- **Side panel.** A sortable station list with filters All, Heard in Scan, Ever Heard and Unheard Nearby. Click a row to focus its pin; double-click to tune.
- **Layers.** Known Stations, Heard Stations, Reception Rays, and Propagation Overlay (8 direction sectors showing how far stations were heard). The summary strip shows heard count, max distance, average SNR, best and weakest direction, and DX catches (heard well beyond the radio horizon).

## v3.6.1: scan polish

- Scan results are sorted by **SNR (dB)**, strongest first, by default. The column and direction you choose stay put when you tune a station and come back to Scan, when you click **+ Preset**, and when you switch saved scans in Scan History.
- **Signal (dBFS)** from a live RTL-SDR scan is now scaled correctly: a full-scale signal reads 0 dBFS, and stations read negative values (v3.6.0 showed positive values such as +11.6). SNR is unchanged. Older v3.6.0 live scans are converted to the new scale when loaded; the files themselves are not changed.
- The default **Threshold** is now 12.0 dB, so noisy 8-10 dB hits are left out unless you lower it.
- A new **Quality** column rates each station by SNR: Strong (25 dB or more), Good (16 or more), Weak (11 or more), Marginal (below 11).

## v3.6.0: FM auto-scan, Home link fix, FM tab scroll fix

**FM auto-scan.** Click **Scan** in the toolbar or next to the Monitor button on the tab bar, or press `Ctrl+Shift+S`.

- **Quick Scan** sweeps 88.1-107.9 MHz (100 channels) in 14 wide hops and lists every channel at least *Threshold* dB above the band noise floor (default 8 dB). Channels that are only the skirt of a much stronger neighbour are not counted.
- **Deep Scan** does the Quick Scan first, then listens for about 2 seconds on each station to read stereo and RDS (PI, station name, RadioText).
- **Source** is RTL-SDR when a dongle is found, otherwise Simulated RF. **RF Gain** can be Auto or a manual gain. A live scan releases the dongle from any FM tab first; the FM tab resumes when you leave Scan view or press Tune.
- **Cancel** stops a scan at any time. Cancelled scans are not saved.
- Results are saved automatically to `scans/YYYY-MM-DD_HHMMSS_fm_<quick|deep>.json` in the project folder (override with `RADIO_BROWSER_SCANS`). Opening Scan view shows the most recent saved scan, even after a restart. **Scan History** picks an older scan and **Delete** removes the selected one.
- The results table sorts by any column. **Tune** (or double-click a row) opens `rf.fm.<freq>` and plays it, reusing a tab already on that frequency. **+ Preset** saves the station to your presets (RDS name if known).
- The JSON format (schema version 1) stores `stations` plus the full 100-channel profile in `channels` (signal, noise floor, SNR, occupied width, strongest adjacent channel), so the planned propagation map can read heard and unheard channels without a format change.

**Home page link.** "Try it: rf.fm.97.9" now opens the FM tab. It uses an internal `https://rf.invalid/rf.fm.97.9` link that the browser intercepts before any network request, so Chromium no longer blocks it with `about:blank#blocked`.

**FM tab height.** The FM tab is tighter (smaller frequency text, spacing and waterfall minimum of 180 px, which still grows when there is room) and the whole tab scrolls vertically when the window is too short, so the RDS RadioText line is never cut off behind the taskbar. At a 760 px window height everything fits without scrolling. Left/Right arrows still tune.

## v3.5.4: audio delay / timeshift (up to 10 minutes)

The FM tab has an AUDIO DELAY strip between the signal strip and the presets.

1. Live radio audio is always written into a rolling buffer of up to 10:00 (48 kHz stereo, about 115 MB, allocated only once audio starts playing). So if you have listened for a while, asking for a delay jumps back immediately.
2. Controls: Pause/Resume, a Delay box (m:ss, press Enter), -10s / -1s / +1s / +10s (+ means more delay, further behind live), and Live (back to 0:00 and resume).
3. The badge shows the real state: Live, Delayed -m:ss, Buffering m:ss / m:ss (when the requested delay is longer than the audio buffered so far; playback starts by itself once enough is buffered), or Paused (-m:ss), with (max 10:00) if pause reached the limit.
4. Pause keeps buffering live audio and the delay grows while paused, up to 10:00. Resume continues from the paused spot.
5. Jumps, pause and resume use short 8 ms fades to avoid clicks.
6. Only audio is delayed. The waterfall, spectrum and RDS stay live, and WAV/IQ recording records the live signal.
7. Retuning or stopping the radio clears the buffer and returns to Live, so audio from the previous station never plays on the new one.
8. Audio delay works on live sources (RTL-SDR and IQ file replay). The simulated band has no audio.

## v3.5.3: Windows GPU flags, audio output recovery, version in the title

Includes the v3.5.2 equalizer recovery fix.

1. **Windows blank window.** On Windows, main.py now adds both --disable-gpu and --disable-gpu-compositing to QTWEBENGINE_CHROMIUM_FLAGS before Qt loads. Flags you already set are kept, and neither flag is added twice. RADIO_BROWSER_ENABLE_GPU=1 still turns this off. On Dec 18 the window stayed invisible with a white taskbar preview until both flags were set.
2. **Audio output recovery.** The audio sink thread checks about every 0.5 s whether the sound card is still pulling audio. If a sink that was pulling stops for about 1.8 s, or reports StoppedState with an error, it closes the old sink and starts a fresh one, and prints "Audio output stalled, restarted". Failed restarts back off, from 3 s up to 30 s. A sink that never pulled at all is left alone.
3. **Window title** shows the version, e.g. "Ether Browser v3.5.3".

## v3.5.2: recovery from equalizer divergence and bad samples

Live on 106.7 the audio stopped and no station played until restart. Cause: the CMA equalizer's power estimate is stored as a smoothed value, and a block whose samples were huge overflowed the float32 power calculation to infinity. From then on the normalization gain was zero, so the equalizer output silence. If values became NaN, the NaN stayed in the equalizer history, the discriminator's previous sample, the filter histories and the de-emphasis state, and NaN comparisons meant the Auto "unstable" bypass never triggered.

1. The equalizer computes power in float64 and resets a smoothed power that is non-finite or more than 16x away from the current block. It uses a normalized step, clips the error, and checks weights and output after each block. On divergence, non-finite input or NaN/inf ripple it resets the taps to the identity tap, returns the un-equalized block, and Auto shows "EQ: Auto, bypassed (unstable)" for the hold-off period.
2. Non-finite samples are cleaned before the demodulator, in the FM discriminator (its previous sample is reset if bad), in the filter and de-emphasis states, in the audio effects chain and before the int16 conversion. If the demodulated audio is still non-finite, the whole demodulator is reset.
3. Retuning and Stop/Start radio reset the audio effects chain as well as the demodulator.
4. Warnings are silenced only around the operations that are now handled. When a reset happens the console prints "EQ diverged, reset" and the status line says "EQ diverged, reset: audio recovered automatically."

## v3.5.1: stereo badge, smarter Fit edges, Auto width, Smart EQ

1. **Stereo badge shows what you hear.** "STEREO" only when the stereo you hear is near full (95 % or more). In between it shows "BLEND nn%", and "MONO (weak)" when the blend has faded almost to mono. "MONO" means no 19 kHz pilot. Hover over the badge to see whether the pilot was detected and how much stereo is heard.
2. **Fit edges** picks each edge with a quality score. Priorities: keep the station's own signal, keep spurs and birdies outside, keep neighbours and splatter out (the side facing them is trimmed first and most), narrow deeply on weak stations, and never go below 30 kHz per side. Strong, clean stations stay wide. The spur detector also catches narrow spikes and drifting or hopping birdies.
3. **Auto width** (Radio... > Channel filter, off by default) adapts the filter like a car radio: it narrows when the station is weak or interference intrudes and widens when the signal is clean. It only moves after the same suggestion repeats, and then in 5 kHz steps, so the audio doesn't pump. Dragging an edge, typing edges, Reset edges or Fit edges turns it off.
4. **Static-detection status.** The weak-station note is shorter ("Weak station (11 dB): noise is in-band. ..."). The full status text is always in the tooltip, and clicking the status line shows it too.
5. **Smart EQ.** The EQ checkbox is now a drop-down with **Off**, **Auto** (new default) and **On**. In Auto the equalizer keeps running in the background and measures how much it flattens the signal envelope (ripple before vs. after). It switches in only when the improvement is clear for several blocks, and bypasses on clean signals. If it diverges or makes the envelope worse, it is bypassed as unstable and retried later. Crossfades avoid clicks. The badge on the presets row always shows the real state: "EQ: Auto, active" (green), "EQ: Auto, bypassed (clean)" (grey), "EQ: Auto, bypassed (unstable)" (orange), "EQ: On" (blue), "EQ: Off" (dark grey). On the simulator it shows "EQ: Auto (live/IQ only)". If you had switched the v3.5 EQ on, it stays On.

## FM reception upgrades (v3.5)

### Where the controls are

0. The green Start/Stop button now reads **Stop radio** / **Start radio**, so it isn't confused with Stop rec.
1. **Record row** (under Stop radio/Mute), right side: **Static detection** (toggle), **Fit edges** and **Reset edges**, then Open IQ file...
2. **SIGNAL** caption in the signal strip: **EQ** tick box with its readout (how flat the signal is after the equalizer, and the improvement in dB) and **Blend** tick box with the stereo amount (100% = full stereo, 0% = mono).
2a. **RF GAIN** caption: the **ADC overload readout**. "ADC ok" or "clip 0.3%" in green, and a red **CLIP 37%** above 1 % of 8-bit samples stuck at 0/255. Watch it while you move the RF gain slider (Auto off): it updates twice a second.
3. **Radio...** button (next to Diag) opens Radio settings: the exact filter edges, the **gain optimizer**, **ppm correction** and **bias-tee**.
4. **Waterfall**: drag an edge of the tuning box to change both sides together (as before). **Shift+drag** an edge to move only that side. Double-click inside still resets to 200 kHz.

None of these make the tab taller, and the waterfall height stays fixed.

### Channel filter edges (IF width)

1. Default 125 kHz each side (250 kHz). Each side can be 25 to 150 kHz from the station, in 0.5 kHz steps. Uneven edges are fine, for example -100 / +70 kHz to dodge a strong station above.
2. The filter is applied before the FM demodulator. Uneven edges use a shifted (complex) filter, so the station stays centred for the demodulator.
3. Under about 120 kHz total, stereo is lost.
4. The edges are remembered for the tab, and a preset saved with uneven edges brings them back when you pick it.

### Stereo blend

Instead of snapping between stereo and mono, the tab fades the stereo part out as the stereo signal gets noisy, and back in when it improves. It has a dead band, so it doesn't flutter. The thresholds were calibrated on a real capture of 105.5 MHz: a strong local station (about 39 dB carrier-to-noise, pilot 11.7 %) scores about 21.5 dB and gets full stereo (the first draft gave it only about 40 %). If the pilot is lost, it goes mono at once. Untick **Blend** for the old hard switch. The Audio settings dialog still has its own "Weak-FM stereo blend" (it works after the demodulator); use one or the other.

### Multipath equalizer (EQ)

An adaptive (CMA) equalizer on the channel signal before the demodulator. FM should have a constant envelope; reflections off hills and buildings make it ripple, which you hear as distortion and "picket-fencing". The equalizer learns a 31-tap filter (at the 480 kHz IF, about 31 microseconds of echo) that flattens it again. The readout shows how flat the signal is (100% = perfect) and how much it improved. On synthesized multipath it lowers the ripple about 10x and improves audio SINAD by 4 to 5 dB. It costs about 5 to 7 ms per 68 ms block, about 8 to 10 % of one core (measured on the build box; the test suite prints it). It is **off by default**. On the real 105.5 MHz capture it gained only 0.4 dB because that station has little multipath, so only turn it on where you hear multipath distortion. It needs real signal (live or IQ replay); Simulated RF says "live/IQ only".

### Gain optimizer (Radio settings)

1. Tune a station and press **Optimize gain**. It steps through up to 15 of the tuner's gain settings (the RTL-SDR Blog V4's R828D has 29, from 0 to 49.6 dB), lets each settle, measures the station's SNR and counts 8-bit samples stuck at the limits (overload).
2. Clipping is a hard limit: only gains with less than 0.1 % clipped samples qualify. Among those, it takes the highest SNR. When several are within 1 dB, it picks the one whose level is closest to about 80 counts RMS (of 127.5). The list of results shows in the dialog.
3. **Cancel** puts the old gain back. Retuning also cancels it. It takes about 5 seconds and audio keeps playing (you'll hear the level jump).
4. Not available on an IQ recording (the gain is baked into the file). Simulated RF runs a pretend sweep.

### PPM correction (Radio settings)

1. The dongle's crystal is never exactly on frequency. The error is in parts per million (ppm), so 1 ppm at 100 MHz is 100 Hz. The setting is sent to the dongle (librtlsdr's `rtlsdr_set_freq_correction`) and remembered.
2. **Estimate from this station**: tune a strong, clear FM station and press it. For about 4 seconds the tab reads the FM demodulator's average output. That average is how far the station's carrier sits from where the dongle thinks it is. Dividing that offset by the station frequency gives the ppm error. For example, +2,000 Hz at 97.9 MHz means -20 ppm. Press **Use estimate** to apply it.
3. The V4 has a 1 ppm TCXO, so expect 0 to 2 ppm. Broadcast stations can be off by a few Hz themselves. Measure on two stations if you want to be sure.
4. On an IQ recording it measures but doesn't apply (it would only affect the live dongle).

### Bias-tee (Radio settings)

Puts 5 V on the antenna connector to power an LNA or an active antenna. **Only use it with a powered LNA/antenna that expects it.** It can damage passive gear, and many loop and dipole antennas short DC. It is off by default, is not remembered, and is turned off whenever the radio stops, the tab closes or the app exits. It needs the RTL-SDR Blog `rtlsdr.dll` (it exports `rtlsdr_set_bias_tee`). With another DLL the box is greyed out with an explanation. The monitor view never turns it on.

### Static detection (waterfall overlay)

Press **Static detection**. After a second or two, the waterfall marks probable causes of static near the station:

1. Red band: strong neighbouring station.
2. Orange band: splatter (a neighbour's skirt spilling toward you).
3. Magenta dashed line: narrow spur or birdie.
4. Yellow ticks on the right edge: impulse or broadband noise bursts (rows where the whole span jumped).
5. Purple band: raised noise floor region.
6. White bracket: the station's own occupied bandwidth.

**Fit edges** moves each filter edge in to just short of the nearest marked area on that side. It never cuts into the station's core (up to 100 kHz each side). If nothing is marked on a side, that edge stays where it is. If the problem is inside the station's own band, for example a weak signal, a spur in the passband, or impulses, it says so plainly. In that case filtering can't help: try the gain optimizer and the antenna (placement or a better antenna).

### Audio headroom

The demodulator's output now goes through a soft limiter. Below 0.9 it does nothing; louder peaks are bent smoothly so they never pass full scale. Over-deviated stations peaked at 1.27 before, which clipped in the audio buffer whatever the volume was.

### RF gain: what to expect

FM audio loudness doesn't depend on RF gain. The demodulator only looks at the signal's phase, so lowering the gain only changes noise and overload, not volume. The gain path itself was checked down to the dongle calls: manual mode (`rtlsdr_set_tuner_gain_mode(1)`), then the nearest supported step (the V4's R828D table), applied as soon as you move the slider and again whenever the radio reopens (tab switch or restart). A retune keeps the gain. Use the ADC overload readout to see the effect. The RF GAIN **Auto** box starts ticked, and the slider does nothing (it is greyed out) until you untick it.

## Adding a new radio module

1. Create `modules/am_tab.py` with a class `AmRadioTab(RadioTabWidget)` that implements `tune()`, `stop()`, and `tab_title()`.
2. Call `register_module("am", AmRadioTab)` at the bottom of that file.
3. Import it in `modules/__init__.py` so it registers at startup.

Until a module exists, its mode opens in the generic tab, which shows the parsed mode, frequency, and parameters.

## Status

0. v3.5: FM reception upgrades: wider default channel filter (480 kHz IF), uneven filter edges with Shift+drag, recalibrated stereo blend, audio soft limiter, ADC overload readout, multipath equalizer, gain optimizer, ppm, bias-tee, and static detection with Fit edges. Tested with synthesized signals, the simulator and IQ replay, not yet on a real dongle.
0. v3.4.1 hotfix: fixed a startup freeze on scaled (high-DPI) Windows screens. Resizing the FM tab no longer restyles labels, and styles are only applied when they change.

1. Live FM works end to end against a simulated dongle and synthesized FM signals in the tests. It has not yet been tested with a real dongle.
2. RDS, the monitor view and the audio chain are tested against synthesized signals and a fake dongle. The live multi-channel monitor has not been tried on a real dongle yet.

## v3.7.1: Station Map fixes and defaults

- **Pins, rays and the propagation overlay now draw on their own** once the FCC data and scan
  finish loading (earlier they only appeared after clicking a table row).
- **Online map tiles** are fetched by the app itself and served to the map from a local
  `127.0.0.1` tile server, cached in `map_cache/tiles/` for offline use. The default
  **Map: Streets (dark)** style is OpenStreetMap with a dark filter that keeps towns, roads and
  county/state borders readable; Voyager and CARTO Dark Matter are selectable, and each style
  falls back to the others.
- The map pane starts dark (no white box), takes about 65% of the width, the station table
  fills the side panel and sorts by **SNR (dB)** descending.
- **Starts with heard stations only:** *Known Stations* is unchecked and **Show** is
  **Heard in Scan** by default. With no scan yet the map shows the base map, your location
  and a hint to run a scan. Check **Known Stations** (or set **Show** to **All** /
  **Unheard Nearby**) to see every nearby FCC transmitter; the checkbox and filter stay in sync.
- Returning to **Map** from a station tab is instant when nothing changed, so audio no longer
  stalls.

## v3.7.2: Scan from the Station Map

- **Quick Scan**, **Deep Scan** and **Cancel** are on the Station Map, with a **Band** preset
  (Commercial FM, Commercial AM, NOAA Weather, 2m Ham, 70cm Ham, Airband, Custom), the
  modulation (WBFM / NFM / AM) and **Start / End MHz** boxes. Editing Start, End or Modulation
  switches the Band to Custom. Scans use the Scan page's source, RF gain and threshold, the same
  scanner engine and the same dongle handoff, and only one scan can run at a time.
- When a scan finishes it is saved to `scans/`, selected in the Map's Scan list, added to Station
  History, and the map redraws with the heard stations, rays and propagation overlay.
  NFM / AM bands run a spectral-power scan (Deep Scan's stereo/RDS dwell is WBFM only).
  Scan files now record `modulation`, `start_mhz` and `end_mhz`.
- The Map's **Scan** list starts on **No scan selected** each time the app opens; saved scans
  are still listed for you to pick.
- The default base map is now a clean dark canvas (Esri World Dark Gray Canvas: towns, borders
  and major roads, no green forests or bright rivers). CARTO's keyless tiles now show an
  "API KEY REQUIRED" watermark, so Dark Matter was replaced. Streets (dark) and Voyager stay
  in the **Map:** dropdown.
- The map toolbars were tightened so the window fits at 1280 px wide.

## v3.8.3: cleaner AM, exact home location, bearings and loop overlay

- AM now uses a carrier-referenced AGC (no more hiss swelling up between words) and an 80 Hz
  high-pass filter.
- New AM demodulation modes **SAM-USB** and **SAM-LSB**: synchronous AM using only one sideband.
  Pick whichever side has less interference.
- New **Audio DNR** (Off / Low / Medium / High). Presets: Talk = Medium, Music = Off, Night DX = High.
- AM settings are applied as soon as the dongle finishes opening.
- Station Map: AM frequencies in kHz, a **Bearing** column (true bearing), exact location by street
  address, `lat, lon` or **Pick on Map** (click or drag the home pin, with satellite imagery), and
  a **Loop Overlay** showing your loop antenna's peak and null directions.
- Your location and loop angle are stored only in `~/.radio_browser/map_location.json`. Address
  searches are sent to OpenStreetMap's Nominatim service.
