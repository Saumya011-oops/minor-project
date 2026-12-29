import asyncio
from pathlib import Path
from playwright.async_api import async_playwright
B = Path(__file__).resolve().parent
OUT = B.parent / "assets/diagrams"
IDS = ["arch", "method", "severity", "protocol", "gantt", "unet", "ensemble", "arch_n", "method_n", "severity_n", "ensemble_n"]
async def main():
    async with async_playwright() as p:
        br = await p.chromium.launch(channel="chrome", headless=True)
        for theme in ["leaf", "poster"]:
            pg = await br.new_page(viewport={"width": 1300, "height": 900}, device_scale_factor=3)
            await pg.goto((B / "diagrams.html").as_uri() + f"?theme={theme}"); await pg.wait_for_timeout(600)
            for i in IDS:
                await pg.locator("#" + i).screenshot(path=str(OUT / f"{i}_{theme}.png"))
        await br.close()
asyncio.run(main())
