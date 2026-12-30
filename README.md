# Forerunner

A globe of ocean swell period, made from NOAA's GFS wave forecast. It covers 16 days, shows three
swells, and updates itself four times a day. It costs nothing to run.

## Set it up (about 15 minutes, on a computer)

1. **Create a GitHub account** at github.com if you don't have one, and sign in.
2. **Create a project.** Click **+** (top right), then **New repository**. Name it `forerunner`, choose
   **Public**, and click **Create repository**.
3. **Upload the files.** Click **uploading an existing file**. Open the unzipped `forerunner` folder, select
   everything *inside* it, and drag it onto the page. Click **Commit changes**.
4. **Turn on the website.** Go to **Settings > Pages**. Under **Source**, choose **GitHub Actions**.
5. **Add the update job.** Go back to the **Code** tab, then **Add file > Create new file**. In the name box, type
   exactly `.github/workflows/update.yml`. Open `setup/update.yml` from the unzipped folder in a text
   editor, copy all of it, and paste it in. Click **Commit changes**. This starts the first update.
6. **Watch it run.** Open the **Actions** tab and click the newest run. A green tick means it worked. It can
   take several minutes.
7. **Open your app** at `https://YOUR-GITHUB-NAME.github.io/forerunner/`.
8. **Put it on your phone.** Open that address, then:
   - iPhone (Safari): **Share > Add to Home Screen**
   - Android (Chrome): **menu > Add to Home screen**

If step 6 shows a red cross, click the failed step, copy the last 20 or so lines, and send them to Claude.

## Good to know

- **Updates** are due around 05:43, 11:43, 17:43 and 23:43 UTC. GitHub sometimes starts them late.
- **To update now:** Actions > Update forecast > Run workflow.
- **To add a spot:** edit `site/spots.json`. `top: true` shows it before you zoom in. `face` is the
  direction the beach looks out to sea, in degrees (270 is west). It decides whether wind is called
  onshore or offshore, so correct it here if a label looks wrong.
  `zone` is its time zone.
- **Readings** come from the nearest sea point in NOAA's model (usually within 25 km), not the breaking wave.
- **Times** are the spot's own local time.
- **Week two** of any forecast is an early outlook, and is faded in the chart.
- **Public project:** anyone can see these files and open the address. There are no passwords or personal
  details in them.
- **If you start charging for it,** move the website elsewhere. GitHub's free hosting isn't for businesses.

## What's in here

| File | What it does |
|---|---|
| `build_forecast.py` | Downloads NOAA's newest forecast and shrinks it for phones |
| `requirements.txt` | The Python tools it needs |
| `site/` | The app itself, its icons and the spot list |
| `setup/update.yml` | The schedule, to paste in at step 5 |

Forecast: NOAA GFS-Wave, public data. This project is not affiliated with or endorsed by NOAA.
Coastlines: Apache ECharts map data (Apache License 2.0).

Coastlines: Natural Earth (public domain), loaded from the world-atlas package. Close-up map tiles use NOAA's full quarter-degree grid.
