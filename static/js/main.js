/* ==========================================================================
   FaceGuard front-end interactions
   Vanilla JavaScript: auth, upload gate, detection, history, PDF download.
   ========================================================================== */

(function () {
    "use strict";

    const page = document.body.dataset.page;
    const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
    const state = {
        image: null,
        record: null,
        threshold: 0.5,
        busy: false,
        historyPage: 1,
        historyPages: 0,
    };

    const $ = (selector, scope) => (scope || document).querySelector(selector);
    const $$ = (selector, scope) =>
        Array.from((scope || document).querySelectorAll(selector));

    /* ------------------------------------------------------------------
       Generic helpers
       ------------------------------------------------------------------ */

    class ApiError extends Error {
        constructor(message, status, payload) {
            super(message);
            this.name = "ApiError";
            this.status = status;
            this.payload = payload;
        }
    }

    async function api(path, options) {
        const config = Object.assign(
            { method: "GET", credentials: "same-origin", headers: {} },
            options || {}
        );
        if (config.body && !(config.body instanceof FormData)) {
            config.headers["Content-Type"] = "application/json";
            config.body = JSON.stringify(config.body);
        }

        let response;
        try {
            response = await fetch(path, config);
        } catch (networkError) {
            throw new ApiError("网络连接异常，请确认服务已启动", 0, null);
        }

        let payload = null;
        try {
            payload = await response.json();
        } catch (parseError) {
            payload = null;
        }

        if (response.status === 401 && page !== "login") {
            window.location.replace("/login");
            throw new ApiError("登录状态已失效", 401, payload);
        }

        if (!response.ok || !payload || payload.code !== 200) {
            const message =
                (payload && payload.msg) ||
                "请求失败（HTTP " + response.status + "）";
            throw new ApiError(message, response.status, payload);
        }
        return payload;
    }

    function escapeHtml(value) {
        return String(value == null ? "" : value).replace(/[&<>"']/g, (char) => {
            const entities = {
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;",
            };
            return entities[char];
        });
    }

    function showToast(message, type) {
        let stack = $("#toastContainer");
        if (!stack) {
            stack = document.createElement("div");
            stack.id = "toastContainer";
            stack.className = "toast-stack";
            document.body.appendChild(stack);
        }

        const toast = document.createElement("div");
        toast.className = "toast" + (type ? " is-" + type : "");
        toast.setAttribute("role", "status");

        const icon = document.createElement("span");
        icon.className = "toast__icon";
        icon.innerHTML =
            type === "error" || type === "warning"
                ? '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true">' +
                  '<circle cx="10" cy="10" r="7.2" stroke="currentColor" stroke-width="1.5"/>' +
                  '<path d="M10 6.2v4.6M10 13.1v.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>' +
                  "</svg>"
                : '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true">' +
                  '<circle cx="10" cy="10" r="7.2" stroke="currentColor" stroke-width="1.5"/>' +
                  '<path d="m6.8 10.1 2.1 2.1 4.4-4.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>' +
                  "</svg>";

        const text = document.createElement("span");
        text.textContent = message;

        toast.appendChild(icon);
        toast.appendChild(text);
        stack.appendChild(toast);

        window.setTimeout(function () {
            toast.classList.add("is-leaving");
            window.setTimeout(function () {
                toast.remove();
            }, 200);
        }, 4200);
    }

    function setButtonLoading(button, loading, loadingLabel) {
        if (!button) {
            return;
        }
        const label = $(".btn-label", button);
        const spinner = $(".btn-spinner", button);
        if (label) {
            if (!button.dataset.defaultLabel) {
                button.dataset.defaultLabel = label.textContent;
            }
            label.textContent = loading
                ? loadingLabel || "处理中…"
                : button.dataset.defaultLabel;
        }
        button.classList.toggle("is-loading", loading);
        button.disabled = loading;
        if (spinner) {
            spinner.hidden = !loading;
        }
    }

    function formatPercent(value) {
        const number = Number(value);
        if (!Number.isFinite(number)) {
            return "—";
        }
        return (number * 100).toFixed(1) + "%";
    }

    /* ------------------------------------------------------------------
       Login page
       ------------------------------------------------------------------ */

    function initLogin() {
        const form = $("#loginForm");
        if (!form) {
            return;
        }

        const submit = $("#loginSubmit");
        const errorBox = $("#loginError");
        const username = $("#username");
        const password = $("#password");
        const toggle = $("#passwordToggle");

        if (toggle) {
            toggle.addEventListener("click", function () {
                const isVisible = password.type === "text";
                password.type = isVisible ? "password" : "text";
                toggle.classList.toggle("is-visible", !isVisible);
                toggle.setAttribute("aria-pressed", String(!isVisible));
                toggle.setAttribute(
                    "aria-label",
                    isVisible ? "显示密码" : "隐藏密码"
                );
                password.focus();
            });
        }

        form.addEventListener("submit", async function (event) {
            event.preventDefault();
            errorBox.hidden = true;

            const usernameValue = username.value.trim();
            const passwordValue = password.value;
            if (!usernameValue || !passwordValue) {
                showFormError("请输入用户名和密码");
                return;
            }

            setButtonLoading(submit, true, "正在验证…");
            try {
                await api("/api/login", {
                    method: "POST",
                    body: {
                        username: usernameValue,
                        password: passwordValue,
                    },
                });
                window.location.assign("/index");
            } catch (error) {
                showFormError(error.message || "登录失败，请稍后重试");
                setButtonLoading(submit, false);
                password.select();
            }
        });

        function showFormError(message) {
            errorBox.textContent = message;
            errorBox.hidden = false;
        }
    }

    /* ------------------------------------------------------------------
       Workbench page
       ------------------------------------------------------------------ */

    function initWorkbench() {
        const dropzone = $("#dropzone");
        if (!dropzone) {
            return;
        }

        const fileInput = $("#fileInput");
        const dropIdle = $("#dropIdle");
        const dropLoading = $("#dropLoading");
        const dropPreview = $("#dropPreview");
        const previewImage = $("#previewImage");
        const previewFormat = $("#previewFormat");
        const replaceBtn = $("#replaceBtn");
        const imageMeta = $("#imageMeta");
        const metaSize = $("#metaSize");
        const metaFormat = $("#metaFormat");
        const metaFaces = $("#metaFaces");
        const thresholdInput = $("#threshold");
        const thresholdOutput = $("#thresholdValue");
        const detectBtn = $("#detectBtn");
        const detectHint = $("#detectHint");
        const resultEmpty = $("#resultEmpty");
        const resultCard = $("#resultCard");
        const probRing = $("#probRing");
        const probValue = $("#probValue");
        const verdictKicker = $("#verdictKicker");
        const verdictLabel = $("#verdictLabel");
        const verdictNote = $("#verdictNote");
        const resultId = $("#resultId");
        const resultThreshold = $("#resultThreshold");
        const resultTime = $("#resultTime");
        const exportBtn = $("#exportBtn");

        updateThreshold();

        thresholdInput.addEventListener("input", updateThreshold);

        dropzone.addEventListener("click", function (event) {
            if (state.busy || event.target.closest("#replaceBtn")) {
                return;
            }
            if (state.image) {
                return;
            }
            fileInput.click();
        });

        dropzone.addEventListener("keydown", function (event) {
            if (
                (event.key === "Enter" || event.key === " ") &&
                !state.busy &&
                !state.image
            ) {
                event.preventDefault();
                fileInput.click();
            }
        });

        ["dragenter", "dragover"].forEach(function (eventName) {
            dropzone.addEventListener(eventName, function (event) {
                event.preventDefault();
                event.stopPropagation();
                if (!state.busy) {
                    dropzone.classList.add("is-dragging");
                }
            });
        });

        ["dragleave", "dragend"].forEach(function (eventName) {
            dropzone.addEventListener(eventName, function (event) {
                event.preventDefault();
                dropzone.classList.remove("is-dragging");
            });
        });

        dropzone.addEventListener("drop", function (event) {
            event.preventDefault();
            event.stopPropagation();
            dropzone.classList.remove("is-dragging");
            if (state.busy) {
                return;
            }
            const files = event.dataTransfer && event.dataTransfer.files;
            if (files && files.length) {
                handleFile(files[0]);
            }
        });

        fileInput.addEventListener("change", function () {
            if (fileInput.files && fileInput.files[0]) {
                handleFile(fileInput.files[0]);
            }
        });

        replaceBtn.addEventListener("click", function (event) {
            event.stopPropagation();
            if (!state.busy) {
                fileInput.click();
            }
        });

        detectBtn.addEventListener("click", runDetection);

        exportBtn.addEventListener("click", function () {
            if (!state.record) {
                showToast("暂无可导出的检测记录", "warning");
                return;
            }
            window.location.assign(
                "/api/export/" + encodeURIComponent(state.record.record_id)
            );
        });

        async function handleFile(file) {
            if (state.busy) {
                return;
            }
            if (!isSupportedFile(file)) {
                showToast("请选择 JPG、JPEG 或 PNG 格式的图片", "error");
                return;
            }
            if (file.size > MAX_UPLOAD_BYTES) {
                showToast("图片大小不能超过 10 MB", "error");
                return;
            }

            state.busy = true;
            const hadImage = Boolean(state.image);
            fileInput.value = "";

            dropIdle.hidden = true;
            dropPreview.hidden = hadImage ? false : true;
            dropLoading.hidden = false;
            detectBtn.disabled = true;
            detectHint.textContent = "正在完成人脸校验，请稍候…";

            const formData = new FormData();
            formData.append("file", file, file.name);

            try {
                const response = await api("/api/upload", {
                    method: "POST",
                    body: formData,
                });
                state.image = response.data;
                state.record = null;
                clearResult();
                renderImage(response.data);
                detectBtn.disabled = false;
                detectHint.textContent = "图像已就绪，可开始鉴伪";
                showToast("人脸校验通过，可以开始鉴伪", "success");
            } catch (error) {
                showToast(error.message || "图片上传失败", "error");
                if (hadImage && state.image) {
                    dropPreview.hidden = false;
                    detectBtn.disabled = false;
                    detectHint.textContent = "保留上一张图像，可重新选择";
                } else {
                    dropIdle.hidden = false;
                    imageMeta.hidden = true;
                    detectBtn.disabled = true;
                    detectHint.textContent = "请先上传一张通过人脸校验的图片";
                }
            } finally {
                dropLoading.hidden = true;
                state.busy = false;
            }
        }

        function renderImage(image) {
            dropzone.classList.add("is-filled");
            dropIdle.hidden = true;
            dropLoading.hidden = true;
            dropPreview.hidden = false;
            previewImage.src = image.thumb_url + "?v=" + Date.now();
            previewImage.alt = "待检测图像，格式 " + image.format;
            previewFormat.textContent =
                image.format + " · " + image.thumb_width + "×" + image.thumb_height;

            imageMeta.hidden = false;
            metaSize.textContent =
                image.original_width + " × " + image.original_height + " px";
            metaFormat.textContent = image.format;
            metaFaces.textContent = image.face_count + " 张";
        }

        function updateThreshold() {
            const value = Number(thresholdInput.value);
            state.threshold = value;
            thresholdOutput.textContent = value.toFixed(2);
            const percent = ((value - 0.1) / (0.99 - 0.1)) * 100;
            thresholdInput.style.setProperty("--fill", percent.toFixed(2) + "%");
        }

        async function runDetection() {
            if (!state.image) {
                showToast("请先上传一张通过人脸校验的图片", "warning");
                return;
            }
            if (state.busy) {
                return;
            }

            state.busy = true;
            setButtonLoading(detectBtn, true, "鉴伪推理中…");
            detectHint.textContent = "模型正在计算伪造概率…";

            try {
                const response = await api("/api/detect", {
                    method: "POST",
                    body: {
                        img_id: state.image.img_id,
                        threshold: Number(state.threshold.toFixed(2)),
                    },
                });
                state.record = response.data;
                renderResult(response.data);
                detectHint.textContent =
                    "检测完成 · 结果已写入检测档案";
            } catch (error) {
                showToast(error.message || "鉴伪检测失败", "error");
                detectHint.textContent = "检测未完成，请重试";
            } finally {
                state.busy = false;
                setButtonLoading(detectBtn, false);
                detectBtn.disabled = !state.image;
            }
        }

        function renderResult(record) {
            const probability = Number(record.probability);
            const percent = Math.max(0, Math.min(100, probability * 100));

            resultEmpty.hidden = true;
            resultCard.hidden = false;
            resultCard.classList.toggle("is-fake", Boolean(record.is_fake));
            resultCard.classList.toggle("is-real", !record.is_fake);
            probRing.style.setProperty("--prob", percent.toFixed(2));
            probValue.textContent = formatPercent(probability);
            verdictLabel.textContent = record.label;
            verdictKicker.textContent = record.is_fake
                ? "SPOOF SIGNAL / 风险信号"
                : "AUTHENTIC SIGNAL / 真实信号";
            verdictNote.textContent = record.is_fake
                ? "伪造概率达到或超过当前阈值，请结合人工复核。"
                : "伪造概率低于当前阈值，暂未发现明显伪造特征。";
            resultId.textContent = "#" + record.record_id;
            resultThreshold.textContent = Number(
                record.threshold_used
            ).toFixed(2);
            resultTime.textContent = record.detect_time;

            if (window.matchMedia("(max-width: 760px)").matches) {
                resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
            }
        }

        function clearResult() {
            resultCard.hidden = true;
            resultEmpty.hidden = false;
            resultCard.classList.remove("is-fake", "is-real");
            probRing.style.setProperty("--prob", 0);
        }
    }

    function isSupportedFile(file) {
        const name = String(file.name || "").toLowerCase();
        return (
            file.type === "image/jpeg" ||
            file.type === "image/png" ||
            /\.(jpe?g|png)$/.test(name)
        );
    }

    /* ------------------------------------------------------------------
       History page
       ------------------------------------------------------------------ */

    function initHistory() {
        const body = $("#historyBody");
        if (!body) {
            return;
        }

        const loading = $("#historyLoading");
        const tableWrap = $("#historyTableWrap");
        const empty = $("#historyEmpty");
        const pager = $("#pager");
        const prevPage = $("#prevPage");
        const nextPage = $("#nextPage");
        const pagerSummary = $("#pagerSummary");
        const pageChip = $("#pageChip");
        const tableCaption = $("#tableCaption");
        const statTotal = $("#statTotal");
        const statPage = $("#statPage");
        const statPageHint = $("#statPageHint");

        prevPage.addEventListener("click", function () {
            if (state.historyPage > 1) {
                loadHistory(state.historyPage - 1);
            }
        });

        nextPage.addEventListener("click", function () {
            if (state.historyPage < state.historyPages) {
                loadHistory(state.historyPage + 1);
            }
        });

        body.addEventListener("click", function (event) {
            const button = event.target.closest("[data-export-id]");
            if (!button) {
                return;
            }
            window.location.assign(
                "/api/export/" + encodeURIComponent(button.dataset.exportId)
            );
        });

        loadHistory(1);

        async function loadHistory(pageNumber) {
            loading.hidden = false;
            tableWrap.hidden = true;
            empty.hidden = true;
            pager.hidden = true;
            tableCaption.textContent = "正在读取本地记录…";

            try {
                const response = await api(
                    "/api/history?page=" + pageNumber + "&size=10"
                );
                const data = response.data;
                state.historyPage = data.page;
                state.historyPages = data.pages;
                statTotal.textContent = String(data.total);
                pageChip.textContent = "PAGE " + data.page;

                if (data.records.length === 0) {
                    statPage.textContent = "0 / 0";
                    statPageHint.textContent = "暂无记录";
                    tableCaption.textContent = "暂无检测记录";
                    loading.hidden = true;
                    empty.hidden = false;
                    pager.hidden = true;
                    return;
                }

                statPage.textContent = data.page + " / " + data.pages;
                statPageHint.textContent = data.records.length + " 条本页记录";
                tableCaption.textContent =
                    "共 " + data.total + " 条记录 · 按检测时间倒序";
                body.innerHTML = data.records.map(rowTemplate).join("");
                loading.hidden = true;
                tableWrap.hidden = false;
                pager.hidden = false;
                pagerSummary.textContent =
                    "第 " +
                    data.page +
                    " / " +
                    data.pages +
                    " 页 · 共 " +
                    data.total +
                    " 条";
                prevPage.disabled = data.page <= 1;
                nextPage.disabled = data.page >= data.pages;
            } catch (error) {
                loading.hidden = true;
                empty.hidden = false;
                pageChip.textContent = "OFFLINE";
                tableCaption.textContent = "记录读取失败";
                showToast(error.message || "历史记录加载失败", "error");
            }
        }

        function rowTemplate(record) {
            const labelClass = record.is_fake ? "is-fake" : "is-real";
            const barClass = record.is_fake ? "" : "is-real";
            const probability = Number(record.probability) || 0;
            const percent = Math.max(0, Math.min(100, probability * 100));
            return (
                '<tr data-record="' +
                escapeHtml(record.record_id) +
                '">' +
                '<td><div class="thumb-cell">' +
                '<img class="record-thumb" src="' +
                escapeHtml(record.thumb_url) +
                '" alt="检测缩略图" loading="lazy">' +
                '<span><span class="record-id">#' +
                escapeHtml(record.record_id) +
                '</span><span class="record-id-label">DETECTION</span></span>' +
                "</div></td>" +
                '<td><span class="verdict-pill ' +
                labelClass +
                '">' +
                escapeHtml(record.label) +
                "</span></td>" +
                '<td><div class="prob-cell"><strong>' +
                escapeHtml(formatPercent(probability)) +
                '</strong><span class="mini-bar"><i class="' +
                barClass +
                '" style="width:' +
                percent.toFixed(1) +
                '%"></i></span></div></td>' +
                '<td><span class="mono-muted">' +
                escapeHtml(Number(record.threshold).toFixed(2)) +
                "</span></td>" +
                '<td><div class="image-info">' +
                escapeHtml(record.width + " × " + record.height + " px") +
                "<small>" +
                escapeHtml(record.format) +
                "</small></div></td>" +
                '<td><span class="time-cell">' +
                escapeHtml(record.time) +
                "</span></td>" +
                '<td class="cell-right"><button class="report-link" type="button" data-export-id="' +
                escapeHtml(record.record_id) +
                '">' +
                '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true">' +
                '<path d="M10 3.5v8.5M6.8 9.2 10 12.4l3.2-3.2M4 16h12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>' +
                "</svg>PDF</button></td>" +
                "</tr>"
            );
        }
    }

    /* ------------------------------------------------------------------
       Shared actions and bootstrap
       ------------------------------------------------------------------ */

    function initLogout() {
        $$('[data-action="logout"]').forEach(function (button) {
            button.addEventListener("click", async function () {
                button.disabled = true;
                try {
                    await api("/api/logout", { method: "POST" });
                } catch (error) {
                    // Even when the session has expired, send the user to login.
                } finally {
                    window.location.replace("/login");
                }
            });
        });
    }

    initLogout();
    if (page === "login") {
        initLogin();
    } else if (page === "index") {
        initWorkbench();
    } else if (page === "history") {
        initHistory();
    }
})();
