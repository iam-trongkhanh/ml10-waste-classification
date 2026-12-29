"""Opt-in end-to-end test. Serve the project root locally and install Python Playwright + Chrome."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8950/app/")
    parser.add_argument("--validation-zip", type=Path, required=True)
    parser.add_argument("--img-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--multi-photo", type=Path)
    args = parser.parse_args()
    meta = json.loads(Path("app/metadata.json").read_text())
    for member in meta["members"]:
        assert hashlib.sha256((Path("app")/member["file"]).read_bytes()).hexdigest() == member["sha256"]
    with ZipFile(args.validation_zip) as z:
        records = list(csv.DictReader(io.StringIO(z.read("best_predictions.csv").decode())))
    # Use the first validation photo per true class. Lossless RGB avoids browser JPEG decoder variation.
    selected = [next(row for row in records if row["label"]==label) for label in meta["classes"]]
    report = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        report["chrome"] = browser.version
        page = browser.new_page(viewport={"width":1365, "height":880})
        failures = []
        page.on("pageerror", lambda ex: failures.append(str(ex)))
        page.goto(args.url)
        page.evaluate("""() => {
            const classify = server.classify;
            server.classify = async data => {
              const r = await classify(data);
              window.lastResult = {prob:r.probabilities,ms:r.elapsed_ms};
              return r;
            };
        }""")
        times, errors = [], []
        for pos, row in enumerate(selected):
            if pos:
                page.click("#reset")
            with Image.open(args.img_root / row["path"].removeprefix("data/raw/")) as photo:
                buf = io.BytesIO()
                photo.convert("RGB").save(buf, format="PNG")
            start = perf_counter()
            page.set_input_files("#file", dict(name=f"{pos}.png",mimeType="image/png",buffer=buf.getvalue()))
            page.wait_for_selector("#summary .score")
            if pos == 0:
                report["cold_to_display_ms"] = round((perf_counter()-start)*1000)
            result = page.evaluate("window.lastResult")
            times.append(result["ms"])
            probs = result["prob"]
            assert page.locator(".score").count()==3 and abs(sum(probs)-1)<1e-5
            assert meta["classes"][probs.index(max(probs))] == row["pred_label"]
            errors.extend(abs(p-float(row["prob_"+c])) for p,c in zip(probs,meta["classes"]))
            page.click("#camMap")
            page.wait_for_function("document.querySelector('#heat').naturalWidth > 0")
            assert page.locator("#heat").is_visible()
            page.click("#original")
        assert max(errors)<1e-4, max(errors)
        report.update(validation_images=len(times),max_probability_delta=max(errors),
                      with_models_loaded_ms=times,median_ms=median(times),gradcam=True)
        page.click("#about")
        page.wait_for_function("document.querySelector('#dialogBody').innerText.includes('95,025%')")
        assert "95,238%" in page.locator("#dialogBody").inner_text()
        page.close()
        phone = browser.new_page(viewport={"width":390,"height":844})
        phone.on("pageerror", lambda ex: failures.append(str(ex)))
        phone.route("**/A-seed1.onnx", lambda r:r.abort())
        phone.goto(args.url)
        sample = "app/gom-assets/samples/food.jpg"
        phone.set_input_files("#file", sample)
        phone.wait_for_selector("#feedback")
        assert "đủ ba mô hình" in phone.locator("#feedback").inner_text()
        assert not phone.locator("#summary .score").count()
        phone.unroute("**/A-seed1.onnx")
        phone.set_input_files("#file", sample)
        phone.wait_for_selector("#summary .score")
        assert phone.evaluate("document.documentElement.scrollWidth<=innerWidth")
        report.update(model_failure_and_retry=True, phone_layout=True)
        if args.multi_photo:
            phone.click("#reset")
            phone.click("#multi")
            phone.set_input_files("#file", str(args.multi_photo))
            phone.wait_for_selector(".countRow")
            report["detection_categories"] = phone.locator(".countRow").count()
            assert report["detection_categories"]>=2
            phone.locator("#threshold").fill("1")
            assert "Chưa thấy" in phone.locator("#summary").inner_text()
            phone.click("#single")
            phone.wait_for_selector("#summary .score")
        assert not failures, failures
        browser.close()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
