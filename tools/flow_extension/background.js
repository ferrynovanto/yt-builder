chrome.sidePanel
    .setPanelBehavior({
        openPanelOnActionClick: true
    })
    .catch(() => {});

function base64ToBlob(base64, mimeType) {
    const byteChars = atob(base64);
    const byteNumbers = new Array(byteChars.length);
    for (let i = 0; i < byteChars.length; i++) {
        byteNumbers[i] = byteChars.charCodeAt(i);
    }
    return new Blob([new Uint8Array(byteNumbers)], {
        type: mimeType || "application/octet-stream"
    });
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "PRESS_ENTER_LOCAL") {
        (async () => {
            try {
                const apiBase = (msg.apiBase || "http://127.0.0.1:8765").replace(/\/+$/, "");
                const resp = await fetch(`${apiBase}/api/vox/send-enter`, {
                    method: "POST"
                });
                const text = await resp.text();
                if (!resp.ok) {
                    sendResponse({
                        ok: false,
                        error: `HTTP ${resp.status}: ${text.slice(0, 200)}`
                    });
                    return;
                }
                sendResponse({
                    ok: true,
                    body: text
                });
            } catch (err) {
                sendResponse({
                    ok: false,
                    error: err?.message || String(err)
                });
            }
        })();
        return true;
    }

    if (msg?.type === "UPLOAD_TO_VOX") {
        (async () => {
            try {
                const {
                    apiBase,
                    slug,
                    bucket,
                    targetFilename,
                    mediaUrl,
                    dataBase64,
                    mimeType
                } = msg.payload;
                let blob;

                if (dataBase64) {
                    blob = base64ToBlob(dataBase64, mimeType);
                } else if (mediaUrl) {
                    const mediaResp = await fetch(mediaUrl, {
                        credentials: "include"
                    });
                    if (!mediaResp.ok) {
                        throw new Error(`Failed to fetch generated media (${mediaResp.status})`);
                    }
                    blob = await mediaResp.blob();
                } else {
                    throw new Error("No media data or URL provided.");
                }

                const form = new FormData();
                form.append("file", blob, targetFilename);
                form.append("bucket", bucket);
                form.append("target_filename", targetFilename);

                const url = `${apiBase.replace(/\/+$/, "")}/api/vox/${encodeURIComponent(slug)}/upload-asset`;
                const uploadResp = await fetch(url, {
                    method: "POST",
                    body: form
                });

                const text = await uploadResp.text();
                if (!uploadResp.ok) {
                    sendResponse({
                        ok: false,
                        status: uploadResp.status,
                        error: text.slice(0, 300)
                    });
                    return;
                }

                sendResponse({
                    ok: true,
                    status: uploadResp.status,
                    body: text
                });
            } catch (err) {
                sendResponse({
                    ok: false,
                    error: err?.message || String(err)
                });
            }
        })();
        return true;
    }
});