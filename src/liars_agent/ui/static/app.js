(() => {
  "use strict";

  const CARD_ORDER = { Q: 0, K: 1, A: 2, JOKER: 3 };
  const SESSION_KEY = "liars_mp_session_v1";
  const LOCAL_LAST_KEY = "liars_mp_last_room_v1";
  const NICKNAME_KEY = "liars_mp_nickname_v1";

  const state = {
    authRequired: false,
    authenticated: false,
    username: null,
    options: null,
    roomCode: null,
    playerToken: null,
    playerId: null,
    view: null,
    lastVersion: -1,
    lastTurnKey: null,
    selectedIndices: new Set(),
    submitting: false,
    sse: null,
    sseRetryMs: 1000,
    sseRetryTimer: null,
    lastLobbySig: null,
    lastSeenResolutionRound: 0,
    resolutionTimer: null,
    toastTimer: null,
    hostClaimUnlockAt: null,
    hostClaimTimer: null,
    chatOpen: false,
    chatInitialized: false,
    chatBySeq: new Map(),
    chatEvictedUpToSeq: 0,
    chatUnreadCount: 0,
    chatSending: false,
    chatComposing: false,
    chatCompositionEndedAt: -Infinity,
    chatPinnedBottom: true,
    chatSessionEpoch: 0,
    chatErrorTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, kind = "info", durationMs = 3500) {
    const el = $("toast-banner");
    el.textContent = msg;
    el.className = "toast";
    if (kind === "error") el.classList.add("toast-error");
    if (kind === "ok") el.classList.add("toast-ok");
    el.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    if (durationMs > 0) {
      state.toastTimer = setTimeout(() => el.classList.add("hidden"), durationMs);
    }
  }

  function setScreen(name) {
    $("screen-login").classList.toggle("hidden", name !== "login");
    $("screen-entry").classList.toggle("hidden", name !== "entry");
    $("screen-room").classList.toggle("hidden", name !== "room");
  }

  function sortCardsCanonical(cards) {
    return [...cards].sort((a, b) => (CARD_ORDER[a] ?? 99) - (CARD_ORDER[b] ?? 99));
  }

  function isTruthfulCard(card, targetRank) {
    return card === targetRank || card === "JOKER";
  }

  function saveTabSession(roomCode, playerToken, playerId, nickname) {
    const payload = JSON.stringify({ roomCode, playerToken, playerId, nickname });
    try {
      sessionStorage.setItem(SESSION_KEY, payload);
      localStorage.setItem(LOCAL_LAST_KEY, payload);
      if (nickname) localStorage.setItem(NICKNAME_KEY, nickname);
    } catch (_) {}
  }

  function loadTabSession() {
    try {
      const raw = sessionStorage.getItem(SESSION_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      return null;
    }
  }

  function loadLocalLastSession() {
    try {
      const raw = localStorage.getItem(LOCAL_LAST_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      return null;
    }
  }

  function clearStoredRoomSession() {
    try {
      sessionStorage.removeItem(SESSION_KEY);
      localStorage.removeItem(LOCAL_LAST_KEY);
    } catch (_) {}
  }

  async function apiRequest(path, { method = "GET", body = null, usePlayerToken = false } = {}) {
    const headers = {};
    if (method !== "GET") {
      headers["Content-Type"] = "application/json";
    }
    if (usePlayerToken && state.playerToken) {
      headers["X-Player-Token"] = state.playerToken;
    }
    const res = await fetch(path, {
      method,
      headers,
      credentials: "same-origin",
      body: method !== "GET" ? JSON.stringify(body ?? {}) : undefined,
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detailText =
        data && typeof data.detail === "string" && data.detail.trim()
          ? data.detail
          : `请求失败 (${res.status})`;
      const err = new Error(detailText);
      err.status = res.status;
      err.code = data && typeof data.code === "string" ? data.code : undefined;
      throw err;
    }
    return data;
  }

  function updateAuthBar() {
    const badge = $("auth-user-badge");
    const logoutBtn = $("logout-btn");
    if (state.authRequired && state.authenticated) {
      badge.textContent = state.username ? `账号：${state.username}` : "已登录";
      badge.classList.remove("hidden");
      logoutBtn.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
      logoutBtn.classList.add("hidden");
    }
  }

  function closeSse() {
    clearTimeout(state.sseRetryTimer);
    state.sseRetryTimer = null;
    if (state.sse) {
      state.sse.close();
      state.sse = null;
    }
  }

  function stopHostClaimTimer() {
    clearInterval(state.hostClaimTimer);
    state.hostClaimTimer = null;
    state.hostClaimUnlockAt = null;
  }

  function resetRoomRuntime({ clearStorage = false } = {}) {
    closeSse();
    stopHostClaimTimer();
    clearTimeout(state.resolutionTimer);
    resetChatState();
    state.roomCode = null;
    state.playerToken = null;
    state.playerId = null;
    state.view = null;
    state.lastVersion = -1;
    state.lastTurnKey = null;
    state.selectedIndices.clear();
    state.lastLobbySig = null;
    state.lastSeenResolutionRound = 0;
    $("resolution-flash").classList.add("hidden");
    if (clearStorage) {
      clearStoredRoomSession();
    }
  }

  function setConnBadge(text, cls) {
    const el = $("room-conn-badge");
    el.textContent = text;
    el.className = `pill ${cls}`;
  }

  async function connectSse() {
    closeSse();
    const targetRoomCode = state.roomCode;
    const targetToken = state.playerToken;
    if (!targetRoomCode || !targetToken) return;
    setConnBadge("实时连接中…", "pill-muted");
    let ticketResp;
    try {
      ticketResp = await apiRequest(`/api/rooms/${encodeURIComponent(targetRoomCode)}/sse-ticket`, {
        method: "POST",
        body: {},
        usePlayerToken: true,
      });
    } catch (err) {
      if (state.roomCode !== targetRoomCode || state.playerToken !== targetToken) return;
      if (err.status === 401 || err.status === 404) {
        handleSessionTerminated(err.message || "房间连接已失效。");
        return;
      }
      scheduleSseReconnect();
      return;
    }

    if (state.roomCode !== targetRoomCode || state.playerToken !== targetToken) return;
    const url = `/api/rooms/${encodeURIComponent(targetRoomCode)}/events?ticket=${encodeURIComponent(ticketResp.ticket)}`;
    const es = new EventSource(url);
    state.sse = es;

    es.onopen = () => {
      state.sseRetryMs = 1000;
      setConnBadge("实时已连接", "pill-ok");
    };

    es.addEventListener("state", (ev) => {
      if (state.sse !== es || state.roomCode !== targetRoomCode) return;
      try {
        const nextView = JSON.parse(ev.data);
        applyRoomView(nextView);
      } catch (_) {}
    });

    es.addEventListener("chat", (ev) => {
      if (state.sse !== es || state.roomCode !== targetRoomCode) return;
      try {
        const msg = JSON.parse(ev.data);
        ingestChatMessages([msg], { countUnread: true });
      } catch (_) {}
    });

    for (const termEv of ["kicked", "taken_over", "left", "closed"]) {
      es.addEventListener(termEv, (ev) => {
        let reason = "已退出房间。";
        try {
          const d = JSON.parse(ev.data);
          if (d && d.reason) reason = d.reason;
        } catch (_) {}
        handleSessionTerminated(reason);
      });
    }

    es.onerror = () => {
      if (state.sse !== es) return;
      es.close();
      state.sse = null;
      setConnBadge("连接中断，重连中…", "pill-warn");
      scheduleSseReconnect();
    };
  }

  function scheduleSseReconnect() {
    if (!state.roomCode || !state.playerToken) return;
    clearTimeout(state.sseRetryTimer);
    const delay = state.sseRetryMs;
    state.sseRetryMs = Math.min(8000, Math.round(state.sseRetryMs * 1.6));
    state.sseRetryTimer = setTimeout(async () => {
      if (!state.roomCode || !state.playerToken) return;
      try {
        const latest = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/state`, {
          usePlayerToken: true,
        });
        applyRoomView(latest);
        await connectSse();
      } catch (err) {
        if (err.status === 401 || err.status === 404) {
          handleSessionTerminated(err.message || "房间已关闭或身份失效。");
          return;
        }
        scheduleSseReconnect();
      }
    }, delay);
  }

  function handleSessionTerminated(message) {
    resetRoomRuntime({ clearStorage: true });
    showEntryScreen();
    if (message) showToast(message, "error", 5000);
  }

  async function enterRoomSession(resp, nickname) {
    resetChatState();
    state.roomCode = resp.room_code;
    state.playerToken = resp.player_token;
    state.playerId = resp.player_id;
    state.lastVersion = -1;
    state.lastLobbySig = null;
    state.lastSeenResolutionRound = 0;
    syncChatLimitsFromOptions();
    saveTabSession(resp.room_code, resp.player_token, resp.player_id, nickname || resp.state?.me?.nickname || "");
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.set("room", resp.room_code);
    window.history.replaceState(null, "", nextUrl.toString());
    setScreen("room");
    applyRoomView(resp.state);
    await connectSse();
  }

  function applyRoomView(view) {
    if (!view || view.room_code !== state.roomCode) return;
    if (typeof view.version === "number" && view.version < state.lastVersion) {
      return;
    }
    state.lastVersion = view.version;
    state.view = view;

    const turnKey = view.game
      ? `${view.game.game_id}:${view.game.round_id}:${view.game.step_id}:${view.version}`
      : `lobby:${view.version}`;
    if (turnKey !== state.lastTurnKey) {
      state.lastTurnKey = turnKey;
      state.selectedIndices.clear();
    }

    $("room-code-display").textContent = view.room_code;
    updateHostClaimControl(view);
    updateChatHeaderMeta(view);
    if (Array.isArray(view.chat_messages)) {
      ingestChatMessages(view.chat_messages, { countUnread: state.chatInitialized });
    }

    $("view-lobby").classList.toggle("hidden", view.status !== "lobby");
    $("view-game").classList.toggle("hidden", view.status !== "playing" && view.status !== "paused_ai");
    $("view-finished").classList.toggle("hidden", view.status !== "finished");

    if (view.status === "lobby") {
      state.lastSeenResolutionRound = 0;
      renderLobby(view);
    } else if (view.status === "playing" || view.status === "paused_ai") {
      state.lastLobbySig = null;
      renderGame(view);
    } else if (view.status === "finished") {
      state.lastLobbySig = null;
      renderFinished(view);
    }
  }

  function updateHostClaimControl(view) {
    const btn = $("claim-host-btn");
    stopHostClaimTimer();
    if (!view || view.me.is_host || view.host_claim_after_ms === null || view.host_claim_after_ms === undefined) {
      btn.classList.add("hidden");
      return;
    }
    const refreshLabel = () => {
      const remMs = Math.max(0, (state.hostClaimUnlockAt ?? 0) - Date.now());
      btn.classList.remove("hidden");
      if (remMs <= 0) {
        btn.disabled = false;
        btn.textContent = "👑 接任房主";
        clearInterval(state.hostClaimTimer);
        state.hostClaimTimer = null;
      } else {
        btn.disabled = true;
        btn.textContent = `房主离线（${Math.ceil(remMs / 1000)}s 后可接任）`;
      }
    };
    state.hostClaimUnlockAt = Date.now() + Number(view.host_claim_after_ms);
    refreshLabel();
    if (Number(view.host_claim_after_ms) > 0) {
      state.hostClaimTimer = setInterval(refreshLabel, 1000);
    }
  }

  // ---- Render: Waiting Lobby ----

  function makePill(text, cls) {
    const span = document.createElement("span");
    span.className = `pill ${cls}`;
    span.textContent = text;
    return span;
  }

  function renderLobby(view) {
    const sig = JSON.stringify({
      seats: view.seats,
      config: view.config,
      me: view.me,
    });
    if (sig === state.lastLobbySig) return;
    state.lastLobbySig = sig;

    const isHost = view.me.is_host;
    const grid = $("lobby-seats-grid");
    const aiChoices = (state.options && state.options.ai_choices) || [];
    const existingCards = grid.childElementCount === 4 ? [...grid.children] : null;

    for (let i = 0; i < view.seats.length; i++) {
      const s = view.seats[i];
      const seatSig = JSON.stringify({ s, isHost, choicesLen: aiChoices.length });
      if (existingCards && existingCards[i] && existingCards[i].dataset.seatSig === seatSig) {
        continue;
      }

      const card = document.createElement("div");
      card.className = "seat-card";
      card.dataset.seat = String(s.seat);
      card.dataset.seatSig = seatSig;

      const top = document.createElement("div");
      top.className = "seat-top";
      const title = document.createElement("strong");
      title.textContent = `Seat ${s.seat}`;
      const tags = document.createElement("div");
      tags.className = "seat-tags";
      if (s.is_me) tags.appendChild(makePill("你", "pill-me"));
      if (s.is_host) tags.appendChild(makePill("房主", "pill-host"));
      if (s.is_human) {
        tags.appendChild(makePill(s.connected ? "在线" : "离线", s.connected ? "pill-ok" : "pill-warn"));
      } else {
        tags.appendChild(makePill(s.locked_ai ? "锁定 AI" : "AI 补位", "pill-muted"));
      }
      top.append(title, tags);

      const nameEl = document.createElement("div");
      nameEl.className = "seat-name";
      nameEl.textContent = s.is_human ? s.nickname : s.ai_label;
      card.append(top, nameEl);

      if (!s.is_human && isHost) {
        const selWrap = document.createElement("label");
        selWrap.className = "field";
        const selLbl = document.createElement("span");
        selLbl.textContent = "空位 AI 角色";
        const sel = document.createElement("select");
        for (const opt of aiChoices) {
          const o = document.createElement("option");
          o.value = opt.spec;
          o.textContent = opt.label;
          if (opt.spec === s.ai_spec) o.selected = true;
          sel.appendChild(o);
        }
        sel.addEventListener("change", () => {
          patchConfig({ seat_ai_specs: { [s.seat]: sel.value } });
        });
        selWrap.append(selLbl, sel);
        card.appendChild(selWrap);
      }

      const actions = document.createElement("div");
      actions.className = "seat-actions";
      if (!s.is_human && !s.locked_ai) {
        const sitBtn = document.createElement("button");
        sitBtn.type = "button";
        sitBtn.className = "btn btn-ghost btn-sm";
        sitBtn.textContent = "换到此座";
        sitBtn.addEventListener("click", () => switchSeat(s.seat));
        actions.appendChild(sitBtn);
      }
      if (!s.is_human && isHost) {
        const lockBtn = document.createElement("button");
        lockBtn.type = "button";
        lockBtn.className = "btn btn-ghost btn-sm";
        lockBtn.textContent = s.locked_ai ? "解锁入座" : "锁定为AI";
        lockBtn.addEventListener("click", () => {
          patchConfig({ seat_locked_ai: { [s.seat]: !s.locked_ai } });
        });
        actions.appendChild(lockBtn);
      }
      if (s.is_human && !s.is_me && isHost) {
        const kickBtn = document.createElement("button");
        kickBtn.type = "button";
        kickBtn.className = "btn btn-danger-ghost btn-sm";
        kickBtn.textContent = "移出房间";
        kickBtn.addEventListener("click", () => kickSeat(s.seat, s.nickname));
        actions.appendChild(kickBtn);
      }
      if (actions.childElementCount > 0) {
        card.appendChild(actions);
      }
      if (existingCards && existingCards[i]) {
        grid.replaceChild(card, existingCards[i]);
      } else {
        grid.appendChild(card);
      }
    }

    $("lobby-role-hint").textContent = isHost
      ? "你是房主，可调整 AI 阵容并开始对局"
      : "等待房主配置阵容并开始对局";

    const presetBtns = document.querySelectorAll(".preset-btn");
    presetBtns.forEach((b) => {
      b.disabled = !isHost;
    });

    const slider = $("temp-slider");
    slider.value = String(view.config.temperature);
    slider.disabled = !isHost;
    $("temp-value").textContent = Number(view.config.temperature).toFixed(2);

    const randCb = $("randomize-seats-cb");
    randCb.checked = Boolean(view.config.randomize_seats);
    randCb.disabled = !isHost;

    const takeoverSel = $("takeover-ai-select");
    if (takeoverSel.childElementCount === 0 && aiChoices.length > 0) {
      for (const opt of aiChoices) {
        const o = document.createElement("option");
        o.value = opt.spec;
        o.textContent = opt.label;
        takeoverSel.appendChild(o);
      }
    }
    takeoverSel.value = view.config.takeover_ai_spec;
    takeoverSel.disabled = !isHost;

    const startBtn = $("start-game-btn");
    startBtn.disabled = !isHost;
    startBtn.textContent = isHost ? "🎮 开始对局" : "等待房主开始…";
  }

  // ---- Render: Playing Table ----

  function buildRevolverElement(shots, maxC, alive, lethalProb) {
    const wrap = document.createElement("div");
    wrap.className = "seat-stat";
    wrap.append("左轮：");
    for (let i = 0; i < maxC; i++) {
      const dot = document.createElement("span");
      dot.className = i < shots ? "chamber-hit" : "chamber-empty";
      dot.textContent = i < shots ? "●" : "○";
      wrap.appendChild(dot);
    }
    wrap.append(` ${shots}/${maxC}`);
    if (alive) {
      const pct = (Number(lethalProb || 0) * 100).toFixed(1);
      const risk = document.createElement("span");
      risk.className = "muted";
      risk.textContent = `（下枪 ${pct}%）`;
      wrap.appendChild(risk);
    }
    return wrap;
  }

  function renderResolutionFlash(pastRounds) {
    if (!pastRounds || pastRounds.length === 0) return;
    const latest = pastRounds[pastRounds.length - 1];
    if (latest.round_id <= state.lastSeenResolutionRound) return;
    const prevSeen = state.lastSeenResolutionRound;
    state.lastSeenResolutionRound = latest.round_id;
    if (prevSeen === 0 && pastRounds.length > 1) return;

    const flash = $("resolution-flash");
    const cardsTxt = (latest.revealed_cards || []).join(" / ");
    const verdict = latest.was_bluff ? "诈唬成立" : "全为真牌";
    const shotTxt = latest.lethal_shot ? "💥 击中实弹淘汰！" : "幸存";
    flash.textContent =
      `第 ${latest.round_id} 小局亮牌（目标 ${latest.target_rank}）：Seat ${latest.challenger_seat} 质疑 Seat ${latest.claimer_seat} ` +
      `→ 翻开 [${cardsTxt}]（${verdict}）→ Seat ${latest.penalized_seat} 开枪 (${latest.shots_taken_after}/6，${shotTxt})`;
    flash.classList.remove("hidden");
    clearTimeout(state.resolutionTimer);
    state.resolutionTimer = setTimeout(() => {
      flash.classList.add("hidden");
    }, 4800);
  }

  function renderGame(view) {
    const g = view.game;
    const me = view.me;
    renderResolutionFlash(g.past_rounds_history);

    // Banner
    const banner = $("game-banner");
    const bannerText = $("game-banner-text");
    banner.className = "game-banner";
    if (view.status === "paused_ai") {
      banner.classList.add("banner-paused");
      bannerText.textContent = "⚠️ AI 回合暂时暂停，已完成步骤已保留，可点击右侧按钮恢复。";
    } else if (!me.alive) {
      banner.classList.add("banner-dead");
      bannerText.textContent = `☠ 你已被淘汰，正在观战 · 当前轮到 Seat ${g.current_turn_seat}（${g.current_turn_label}）`;
    } else if (g.is_my_turn) {
      banner.classList.add("banner-my-turn");
      bannerText.textContent = g.forced_challenge
        ? `⚠️ 轮到你行动（Seat ${me.seat}）：其余玩家均已空手，请点击「强制质疑」！`
        : `👉 轮到你行动（Seat ${me.seat}）！点击下方手牌出牌，或选择质疑上家。`;
    } else if (me.hand_count === 0) {
      banner.classList.add("banner-empty");
      bannerText.textContent = `✅ 本小局你已打空手牌，等待结算 · 当前 Seat ${g.current_turn_seat}（${g.current_turn_label}）`;
    } else {
      bannerText.textContent = `⏳ 等待 Seat ${g.current_turn_seat}（${g.current_turn_label}）行动…`;
    }

    $("game-round-meta").textContent = `第 ${g.round_id} 小局 · 第 ${g.step_id} 步`;
    $("game-target-rank").textContent = g.target_rank;

    // AI error bar
    const pausedBar = $("ai-paused-bar");
    if (view.status === "paused_ai" && g.ai_error) {
      $("ai-error-text").textContent = g.ai_error;
      pausedBar.classList.remove("hidden");
    } else {
      pausedBar.classList.add("hidden");
    }

    // 4 seat cards
    const grid = $("game-seats-grid");
    grid.replaceChildren();
    for (const p of g.players_public_status) {
      const card = document.createElement("div");
      card.className = "seat-card";
      if (!p.alive) card.classList.add("seat-dead");
      else if (p.seat === g.current_turn_seat) card.classList.add("seat-turn");

      const top = document.createElement("div");
      top.className = "seat-top";
      const title = document.createElement("strong");
      title.textContent = `Seat ${p.seat}`;
      const tags = document.createElement("div");
      tags.className = "seat-tags";
      if (p.is_me) tags.appendChild(makePill("你", "pill-me"));
      if (p.is_host) tags.appendChild(makePill("房主", "pill-host"));
      if (p.alive && p.seat === g.current_turn_seat) tags.appendChild(makePill("当前回合", "pill-turn"));
      if (!p.alive) tags.appendChild(makePill("☠ 淘汰", "pill-dead"));
      else if (p.hand_count === 0) tags.appendChild(makePill("已空手", "pill-muted"));
      if (p.is_human) {
        tags.appendChild(makePill(p.connected ? "在线" : "离线", p.connected ? "pill-ok" : "pill-warn"));
      } else if (p.taken_over) {
        tags.appendChild(makePill("AI托管", "pill-warn"));
      } else {
        tags.appendChild(makePill("AI", "pill-muted"));
      }
      top.append(title, tags);

      const nameEl = document.createElement("div");
      nameEl.className = "seat-name";
      nameEl.textContent = p.display_name;

      const handStat = document.createElement("div");
      handStat.className = "seat-stat";
      const backs = p.hand_count > 0 ? " 🂠".repeat(p.hand_count) : "（空手）";
      handStat.textContent = `手牌：${p.hand_count} 张${backs}`;

      const revStat = buildRevolverElement(p.shots_taken, p.max_chambers || 6, p.alive, p.next_shot_lethal_prob);

      card.append(top, nameEl, handStat, revStat);

      if (me.is_host && p.is_human && !p.is_me && p.alive) {
        const actions = document.createElement("div");
        actions.className = "seat-actions";
        const tkBtn = document.createElement("button");
        tkBtn.type = "button";
        tkBtn.className = p.connected ? "btn btn-ghost btn-sm" : "btn btn-warn btn-sm";
        tkBtn.textContent = "🤖 AI 接管";
        tkBtn.addEventListener("click", () => handleHostTakeover(p.seat, p.display_name, p.connected));
        actions.appendChild(tkBtn);
        card.appendChild(actions);
      }

      grid.appendChild(card);
    }

    // Pending claim box
    const claimBox = $("pending-claim-box");
    claimBox.replaceChildren();
    if (g.last_claim) {
      claimBox.className = "claim-box";
      const claimer = g.players_public_status.find((x) => x.seat === g.last_claim.claimer_seat);
      const claimerName = claimer ? claimer.display_name : `Seat ${g.last_claim.claimer_seat}`;
      const line1 = document.createElement("div");
      line1.className = "muted";
      line1.textContent = "待回应声称（最近一手出牌）";
      const line2 = document.createElement("div");
      line2.append(`Seat ${g.last_claim.claimer_seat}（${claimerName}）暗置打出 `);
      const hl = document.createElement("span");
      hl.className = "claim-highlight";
      hl.textContent = `${g.last_claim.claimed_count} 张 ${g.last_claim.claimed_rank}`;
      line2.appendChild(hl);
      line2.append(`（出后余 ${g.last_claim.claimer_remaining_cards} 张）`);
      claimBox.append(line1, line2);
      if (g.forced_challenge && g.is_my_turn) {
        const forced = document.createElement("div");
        forced.className = "claim-forced";
        forced.textContent = "⚠️ 其余存活玩家均已空手，按规则你必须质疑这一手！";
        claimBox.appendChild(forced);
      }
    } else {
      claimBox.className = "claim-box claim-empty";
      claimBox.textContent = "本小局先手开局：尚无待回应声称，只能选择 1~3 张手牌打出。";
    }

    // Own hand & interactive selection
    renderMyHandAndActions(view);

    // Public logs
    renderCurrentRoundLog($("current-round-log"), g.current_round_history);
    renderPastRoundsLog($("past-rounds-log"), g.past_rounds_history);
  }

  function findMatchingPlayAction(legalActions, selectedCards) {
    if (selectedCards.length < 1 || selectedCards.length > 3) return null;
    const sorted = sortCardsCanonical(selectedCards);
    for (const act of legalActions) {
      if (act.action_type !== "PLAY") continue;
      if (!act.cards || act.cards.length !== sorted.length) continue;
      let match = true;
      for (let i = 0; i < sorted.length; i++) {
        if (act.cards[i] !== sorted[i]) {
          match = false;
          break;
        }
      }
      if (match) return act;
    }
    return null;
  }

  function renderMyHandAndActions(view) {
    const g = view.game;
    const me = view.me;
    const ownHand = g.own_hand || [];
    const targetRank = g.target_rank;
    const canAct = g.is_my_turn && !state.submitting;
    const canPlay = canAct && !g.forced_challenge && g.legal_actions.some((a) => a.action_type === "PLAY");
    const challengeAct = g.legal_actions.find((a) => a.action_type === "CHALLENGE") || null;

    $("my-hand-title").textContent = `你的手牌（Seat ${me.seat} · ${ownHand.length} 张）`;
    if (!me.alive) {
      $("my-hand-hint").textContent = " · 已淘汰";
    } else if (ownHand.length === 0) {
      $("my-hand-hint").textContent = " · 本小局已清空手牌";
    } else if (canPlay) {
      $("my-hand-hint").textContent = " · 点击选择 1~3 张牌打出";
    } else {
      $("my-hand-hint").textContent = "";
    }

    const row = $("my-hand-cards");
    row.replaceChildren();
    if (ownHand.length === 0) {
      const empty = document.createElement("span");
      empty.className = "muted";
      empty.textContent = me.alive ? "（本小局手牌已打空，等待结算）" : "（已淘汰）";
      row.appendChild(empty);
    } else {
      ownHand.forEach((card, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "card-tile";
        if (card === "JOKER") btn.classList.add("card-joker");
        else if (isTruthfulCard(card, targetRank)) btn.classList.add("card-truth");
        if (state.selectedIndices.has(idx)) btn.classList.add("card-selected");
        btn.disabled = !canPlay;

        const rEl = document.createElement("span");
        rEl.className = "card-rank mono";
        rEl.textContent = card;
        const bEl = document.createElement("span");
        bEl.className = "card-badge";
        bEl.textContent = card === "JOKER" ? "★万能" : isTruthfulCard(card, targetRank) ? "✓真牌" : "假牌";
        btn.append(rEl, bEl);

        btn.addEventListener("click", () => {
          if (!canPlay) return;
          if (state.selectedIndices.has(idx)) {
            state.selectedIndices.delete(idx);
          } else {
            if (state.selectedIndices.size >= 3) {
              showToast("每次最多只能打出 3 张牌。", "error", 2000);
              return;
            }
            state.selectedIndices.add(idx);
          }
          renderMyHandAndActions(state.view);
        });
        row.appendChild(btn);
      });
    }

    // Action buttons
    const selectedCards = [...state.selectedIndices]
      .filter((i) => i >= 0 && i < ownHand.length)
      .map((i) => ownHand[i]);
    const matchedPlay = canPlay ? findMatchingPlayAction(g.legal_actions, selectedCards) : null;

    const playBtn = $("play-selected-btn");
    if (matchedPlay) {
      const allTruth = selectedCards.every((c) => isTruthfulCard(c, targetRank));
      playBtn.disabled = false;
      playBtn.textContent = `🃏 打出 ${selectedCards.length} 张（${allTruth ? "全真" : "诈唬"}）`;
    } else {
      playBtn.disabled = true;
      playBtn.textContent = "🃏 打出所选牌";
    }

    const chalBtn = $("challenge-btn");
    chalBtn.disabled = !(canAct && challengeAct);
    chalBtn.textContent = g.forced_challenge ? "⚠️ 强制质疑" : "🎯 质疑上家";

    // Played cards strip
    const playedWrap = $("my-played-cards");
    playedWrap.replaceChildren();
    const played = g.own_played_cards_this_round || [];
    if (played.length === 0) {
      const none = document.createElement("span");
      none.className = "muted";
      none.textContent = "暂无";
      playedWrap.appendChild(none);
    } else {
      for (const c of played) {
        const chip = document.createElement("span");
        chip.className = "played-chip mono";
        chip.textContent = c;
        playedWrap.appendChild(chip);
      }
    }
  }

  function renderCurrentRoundLog(listEl, events) {
    listEl.replaceChildren();
    if (!events || events.length === 0) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "本小局尚无公开行动。";
      listEl.appendChild(li);
      return;
    }
    for (const ev of events) {
      const li = document.createElement("li");
      if (ev.action_type === "PLAY") {
        li.textContent = `Seat ${ev.actor_seat} 声称出 ${ev.claimed_count} 张 ${ev.claimed_rank}（余 ${ev.actor_remaining_cards} 张）`;
      } else {
        const tag = ev.forced_challenge ? "强制质疑" : "主动质疑";
        li.textContent = `Seat ${ev.actor_seat} 发起${tag}！`;
      }
      listEl.appendChild(li);
    }
  }

  function renderPastRoundsLog(listEl, rounds) {
    listEl.replaceChildren();
    if (!rounds || rounds.length === 0) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "暂无历史小局结算。";
      listEl.appendChild(li);
      return;
    }
    for (const r of [...rounds].reverse()) {
      const li = document.createElement("li");
      const cardsTxt = (r.revealed_cards || []).join(" / ");
      const verdict = r.was_bluff ? "诈唬成立" : "全为真牌";
      const shotTxt = r.lethal_shot ? "💥 淘汰" : "幸存";
      li.textContent =
        `第 ${r.round_id} 小局（目标 ${r.target_rank}）：Seat ${r.challenger_seat} 质疑 Seat ${r.claimer_seat} ` +
        `→ [${cardsTxt}]（${verdict}）→ Seat ${r.penalized_seat} 开枪 ${r.shots_taken_after}/6（${shotTxt}）`;
      listEl.appendChild(li);
    }
  }

  // ---- Render: Concise Finished View ----

  function renderFinished(view) {
    const g = view.game;
    const me = view.me;
    const won = g.winner_seat === me.seat;

    const banner = $("finished-banner");
    banner.className = "finished-banner";
    if (!won) banner.classList.add("banner-lost");

    $("finished-title").textContent = won
      ? `🏆 恭喜获胜！你（Seat ${me.seat}）赢得本场对局`
      : `🏁 对局结束：Seat ${g.winner_seat}（${g.winner_label}）获胜`;
    $("finished-subtitle").textContent = `共进行了 ${g.total_rounds} 小局 · ${g.total_steps} 步`;

    const saveEl = $("finished-save-status");
    if (g.saved_to_disk) {
      saveEl.textContent = "✅ 本局完整对局数据已自动保存至本地";
    } else if (g.save_error) {
      saveEl.textContent = `⚠️ ${g.save_error}`;
    } else {
      saveEl.textContent = "本局未开启本地落盘";
    }

    $("rematch-btn").classList.toggle("hidden", !me.is_host);
    $("rematch-wait-hint").classList.toggle("hidden", me.is_host);

    const grid = $("finished-seats-grid");
    grid.replaceChildren();
    for (const p of g.players_public_status) {
      const card = document.createElement("div");
      card.className = "seat-card";
      if (p.seat === g.winner_seat) card.classList.add("seat-winner");
      else if (!p.alive) card.classList.add("seat-dead");

      const top = document.createElement("div");
      top.className = "seat-top";
      const title = document.createElement("strong");
      title.textContent = `Seat ${p.seat}`;
      const tags = document.createElement("div");
      tags.className = "seat-tags";
      if (p.is_me) tags.appendChild(makePill("你", "pill-me"));
      if (p.seat === g.winner_seat) tags.appendChild(makePill("👑 胜者", "pill-ok"));
      if (!p.alive) tags.appendChild(makePill("☠ 淘汰", "pill-dead"));
      if (p.taken_over) tags.appendChild(makePill("AI托管", "pill-warn"));
      top.append(title, tags);

      const nameEl = document.createElement("div");
      nameEl.className = "seat-name";
      nameEl.textContent = p.display_name;

      const revStat = buildRevolverElement(p.shots_taken, p.max_chambers || 6, p.alive, p.next_shot_lethal_prob);
      card.append(top, nameEl, revStat);
      grid.appendChild(card);
    }

    renderPastRoundsLog($("finished-rounds-log"), g.past_rounds_history);
  }

  // ---- Floating Room Chat ----

  function getChatMaxLen() {
    const raw = Number(state.options && state.options.chat && state.options.chat.max_message_len);
    return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 200;
  }

  function getChatMaxHistory() {
    const raw = Number(state.options && state.options.chat && state.options.chat.max_history);
    return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 100;
  }

  function syncChatLimitsFromOptions() {
    const input = $("chat-input");
    if (!input) return;
    const maxLen = getChatMaxLen();
    input.maxLength = maxLen;
    updateChatCharCount();
  }

  function updateChatCharCount() {
    const input = $("chat-input");
    const countEl = $("chat-char-count");
    if (!input || !countEl) return;
    const maxLen = getChatMaxLen();
    const len = input.value.length;
    countEl.textContent = `${len}/${maxLen}`;
    countEl.classList.toggle("near-limit", len >= Math.floor(maxLen * 0.85));
  }

  function clearChatError() {
    clearTimeout(state.chatErrorTimer);
    state.chatErrorTimer = null;
    const el = $("chat-error");
    if (el) {
      el.textContent = "";
      el.classList.add("hidden");
    }
  }

  function showChatError(message) {
    const el = $("chat-error");
    if (!el) return;
    el.textContent = message;
    el.classList.remove("hidden");
    clearTimeout(state.chatErrorTimer);
    state.chatErrorTimer = setTimeout(() => {
      el.classList.add("hidden");
    }, 4500);
  }

  function updateChatUnreadBadge() {
    const badge = $("chat-unread-badge");
    const fab = $("chat-fab");
    if (!badge || !fab) return;
    const count = state.chatUnreadCount;
    if (count > 0 && !state.chatOpen) {
      badge.textContent = count > 99 ? "99+" : String(count);
      badge.classList.remove("hidden");
      fab.classList.add("chat-fab-has-unread");
    } else {
      badge.textContent = "0";
      badge.classList.add("hidden");
      fab.classList.remove("chat-fab-has-unread");
    }
  }

  function updateChatHeaderMeta(view) {
    const badge = $("chat-online-badge");
    if (!badge || !view) return;
    const onlineHumans = (view.seats || []).filter((s) => s.is_human && s.connected).length;
    badge.textContent = `${onlineHumans} 人在线`;
    badge.className = `pill ${onlineHumans > 0 ? "pill-ok" : "pill-muted"}`;
  }

  function isChatNearBottom(listEl) {
    if (!listEl) return true;
    return listEl.scrollHeight - listEl.scrollTop - listEl.clientHeight <= 48;
  }

  function scrollChatToBottom() {
    const listEl = $("chat-messages");
    if (listEl) {
      listEl.scrollTop = listEl.scrollHeight;
    }
    state.chatPinnedBottom = true;
    const jumpBtn = $("chat-jump-btn");
    if (jumpBtn) jumpBtn.classList.add("hidden");
  }

  function setChatOpen(open) {
    const panel = $("chat-panel");
    const fab = $("chat-fab");
    if (!panel || !fab) return;
    state.chatOpen = Boolean(open);
    panel.classList.toggle("hidden", !state.chatOpen);
    fab.classList.toggle("hidden", state.chatOpen);
    fab.setAttribute("aria-expanded", String(state.chatOpen));
    if (state.chatOpen) {
      state.chatUnreadCount = 0;
      updateChatUnreadBadge();
      scrollChatToBottom();
      const input = $("chat-input");
      if (input && !window.matchMedia("(max-width: 640px)").matches) {
        input.focus();
      }
    }
  }

  function resetChatState() {
    state.chatSessionEpoch += 1;
    state.chatOpen = false;
    state.chatInitialized = false;
    state.chatBySeq.clear();
    state.chatEvictedUpToSeq = 0;
    state.chatUnreadCount = 0;
    state.chatSending = false;
    state.chatComposing = false;
    state.chatCompositionEndedAt = -Infinity;
    state.chatPinnedBottom = true;
    clearChatError();

    const panel = $("chat-panel");
    const fab = $("chat-fab");
    const jumpBtn = $("chat-jump-btn");
    const input = $("chat-input");
    const sendBtn = $("chat-send-btn");
    if (panel) panel.classList.add("hidden");
    if (fab) {
      fab.classList.remove("hidden", "chat-fab-has-unread");
      fab.setAttribute("aria-expanded", "false");
    }
    if (jumpBtn) jumpBtn.classList.add("hidden");
    if (input) {
      input.value = "";
      input.readOnly = false;
    }
    if (sendBtn) sendBtn.disabled = false;
    updateChatUnreadBadge();
    updateChatCharCount();
    renderChatMessages();
  }

  function formatChatTime(isoStr) {
    if (!isoStr) return "";
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) return "";
    const hh = String(dt.getHours()).padStart(2, "0");
    const mm = String(dt.getMinutes()).padStart(2, "0");
    return `${hh}:${mm}`;
  }

  function buildChatItemElement(msg) {
    const wrap = document.createElement("div");
    wrap.className = "chat-item";
    wrap.dataset.seq = String(msg.seq);

    if (msg.kind === "system") {
      wrap.classList.add("chat-item-system");
      const pill = document.createElement("span");
      pill.className = "chat-system-pill";
      const timeStr = formatChatTime(msg.created_at);
      pill.textContent = timeStr ? `${msg.text} · ${timeStr}` : msg.text;
      wrap.appendChild(pill);
      return wrap;
    }

    const isSelf = Boolean(msg.sender_player_id && msg.sender_player_id === state.playerId);
    wrap.classList.add(isSelf ? "chat-item-self" : "chat-item-other");

    const meta = document.createElement("div");
    meta.className = "chat-meta";
    const nameEl = document.createElement("span");
    const seatPrefix = typeof msg.sender_seat === "number" ? `Seat ${msg.sender_seat}` : "";
    if (isSelf) {
      nameEl.textContent = seatPrefix ? `我（${seatPrefix}）` : "我";
    } else {
      const nick = msg.sender_name || "玩家";
      nameEl.textContent = seatPrefix ? `${seatPrefix} · ${nick}` : nick;
    }
    meta.appendChild(nameEl);
    if (msg.sender_alive === false) {
      meta.appendChild(makePill("观战", "pill-dead"));
    }
    const timeStr = formatChatTime(msg.created_at);
    if (timeStr) {
      const timeEl = document.createElement("span");
      timeEl.className = "chat-time mono";
      timeEl.textContent = timeStr;
      meta.appendChild(timeEl);
    }

    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    bubble.textContent = msg.text || "";

    wrap.append(meta, bubble);
    return wrap;
  }

  function renderChatMessages() {
    const listEl = $("chat-messages");
    if (!listEl) return;
    listEl.replaceChildren();
    if (state.chatBySeq.size === 0) {
      const empty = document.createElement("div");
      empty.className = "chat-empty";
      empty.textContent = "暂无聊天消息，打个招呼或开始心理博弈吧～";
      listEl.appendChild(empty);
      return;
    }
    const ordered = [...state.chatBySeq.values()].sort((a, b) => a.seq - b.seq);
    for (const msg of ordered) {
      listEl.appendChild(buildChatItemElement(msg));
    }
  }

  function getMinCachedChatSeq() {
    let minSeq = Infinity;
    for (const k of state.chatBySeq.keys()) {
      if (k < minSeq) minSeq = k;
    }
    return minSeq;
  }

  function ingestChatMessages(messages, { countUnread = false, forceScroll = false } = {}) {
    if (!Array.isArray(messages)) return;
    const maxHistory = getChatMaxHistory();
    const sorted = [...messages]
      .filter((m) => m && typeof m.seq === "number")
      .sort((a, b) => a.seq - b.seq);

    let addedCount = 0;
    let hasNewFromSelf = false;
    for (const msg of sorted) {
      if (msg.seq <= state.chatEvictedUpToSeq || state.chatBySeq.has(msg.seq)) {
        continue;
      }
      if (state.chatBySeq.size >= maxHistory && msg.seq < getMinCachedChatSeq()) {
        continue;
      }
      state.chatBySeq.set(msg.seq, msg);
      addedCount += 1;
      const isSelf = Boolean(msg.sender_player_id && msg.sender_player_id === state.playerId);
      if (msg.kind === "user" && isSelf) {
        hasNewFromSelf = true;
      }
      if (countUnread && !state.chatOpen && msg.kind === "user" && !isSelf) {
        state.chatUnreadCount += 1;
      }
    }

    if (state.chatBySeq.size > maxHistory) {
      const keysAsc = [...state.chatBySeq.keys()].sort((a, b) => a - b);
      const overflow = state.chatBySeq.size - maxHistory;
      for (let i = 0; i < overflow; i++) {
        const evictedSeq = keysAsc[i];
        state.chatBySeq.delete(evictedSeq);
        if (evictedSeq > state.chatEvictedUpToSeq) {
          state.chatEvictedUpToSeq = evictedSeq;
        }
      }
    }

    state.chatInitialized = true;
    updateChatUnreadBadge();

    const listEl = $("chat-messages");
    if (!listEl) return;
    if (addedCount === 0 && listEl.childElementCount > 0) {
      return;
    }

    const wasAtBottom = state.chatOpen
      ? state.chatPinnedBottom || isChatNearBottom(listEl)
      : true;
    const prevScrollTop = listEl.scrollTop;

    renderChatMessages();

    if (state.chatOpen) {
      if (forceScroll || wasAtBottom || hasNewFromSelf) {
        scrollChatToBottom();
      } else if (addedCount > 0) {
        listEl.scrollTop = prevScrollTop;
        const jumpBtn = $("chat-jump-btn");
        if (jumpBtn) jumpBtn.classList.remove("hidden");
      }
    }
  }

  function isImeActiveOrRecent(ev) {
    if (state.chatComposing) return true;
    if (ev && (ev.isComposing || ev.keyCode === 229)) return true;
    return performance.now() - state.chatCompositionEndedAt < 50;
  }

  async function sendChatMessage() {
    if (!state.roomCode || !state.playerToken || state.chatSending) return;
    const input = $("chat-input");
    const sendBtn = $("chat-send-btn");
    if (!input || !sendBtn) return;

    const rawText = input.value;
    if (!rawText.trim()) {
      showChatError("消息内容不能为空。");
      return;
    }

    const targetRoomCode = state.roomCode;
    const targetToken = state.playerToken;
    const epoch = state.chatSessionEpoch;

    state.chatSending = true;
    input.readOnly = true;
    sendBtn.disabled = true;
    clearChatError();

    try {
      const resp = await apiRequest(`/api/rooms/${encodeURIComponent(targetRoomCode)}/chat`, {
        method: "POST",
        body: { text: rawText },
        usePlayerToken: true,
      });
      if (
        state.chatSessionEpoch !== epoch ||
        state.roomCode !== targetRoomCode ||
        state.playerToken !== targetToken
      ) {
        return;
      }
      input.value = "";
      updateChatCharCount();
      if (resp && resp.message) {
        ingestChatMessages([resp.message], { countUnread: false, forceScroll: true });
      }
    } catch (err) {
      if (
        state.chatSessionEpoch !== epoch ||
        state.roomCode !== targetRoomCode ||
        state.playerToken !== targetToken
      ) {
        return;
      }
      if (err.status === 401 || err.status === 404) {
        handleSessionTerminated(err.message || "房间连接已失效。");
        return;
      }
      showChatError(err.message);
      showToast(err.message, "error");
    } finally {
      if (state.chatSessionEpoch === epoch) {
        state.chatSending = false;
        input.readOnly = false;
        sendBtn.disabled = false;
        if (state.chatOpen && !window.matchMedia("(max-width: 640px)").matches) {
          input.focus();
        }
      }
    }
  }

  // ---- Actions ----

  async function patchConfig(payload) {
    if (!state.roomCode) return;
    try {
      const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/config`, {
        method: "PATCH",
        body: payload,
        usePlayerToken: true,
      });
      applyRoomView(view);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function switchSeat(targetSeat) {
    try {
      const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/seat`, {
        method: "POST",
        body: { seat: targetSeat },
        usePlayerToken: true,
      });
      applyRoomView(view);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function kickSeat(targetSeat, nickname) {
    if (!window.confirm(`确定将 Seat ${targetSeat}（${nickname}）移出房间吗？`)) return;
    try {
      const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/kick`, {
        method: "POST",
        body: { seat: targetSeat },
        usePlayerToken: true,
      });
      applyRoomView(view);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleHostTakeover(targetSeat, name, isConnected) {
    const msg = isConnected
      ? `Seat ${targetSeat}（${name}）当前仍在线，确定强制交由 AI 接管吗？`
      : `确定让 AI 接管离线玩家 Seat ${targetSeat}（${name}）吗？`;
    if (!window.confirm(msg)) return;
    try {
      const resp = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/takeover`, {
        method: "POST",
        body: { seat: targetSeat },
        usePlayerToken: true,
      });
      if (resp.room_closed) {
        handleSessionTerminated("房间已无真人玩家，对局结束。");
      } else if (resp.state) {
        applyRoomView(resp.state);
        showToast(`Seat ${targetSeat} 已交由 AI 接管。`, "ok");
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function submitActionId(actionId) {
    if (state.submitting || !state.view || !state.roomCode) return;
    state.submitting = true;
    renderMyHandAndActions(state.view);
    try {
      const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/action`, {
        method: "POST",
        body: { action_id: actionId, expected_version: state.view.version },
        usePlayerToken: true,
      });
      state.selectedIndices.clear();
      applyRoomView(view);
    } catch (err) {
      showToast(err.message, "error");
      if (err.status === 409) {
        try {
          const latest = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/state`, {
            usePlayerToken: true,
          });
          applyRoomView(latest);
        } catch (_) {}
      }
    } finally {
      state.submitting = false;
      if (state.view && (state.view.status === "playing" || state.view.status === "paused_ai")) {
        renderMyHandAndActions(state.view);
      }
    }
  }

  async function showEntryScreen() {
    setScreen("entry");
    const urlParams = new URLSearchParams(window.location.search);
    const inviteCode = (urlParams.get("room") || "").trim().toUpperCase();
    if (inviteCode) {
      $("join-code").value = inviteCode;
    }

    try {
      const savedNick = localStorage.getItem(NICKNAME_KEY);
      if (savedNick && !$("entry-nickname").value) {
        $("entry-nickname").value = savedNick;
      }
    } catch (_) {}

    // Only offer manual restore button on bare lobby (never auto-hijack when opening ?room=CODE).
    const lastLocal = loadLocalLastSession();
    const restoreBar = $("restore-bar");
    if (!inviteCode && lastLocal && lastLocal.roomCode && lastLocal.playerToken) {
      $("restore-text").textContent = `检测到上次房间 ${lastLocal.roomCode}（${lastLocal.nickname || "玩家"}），是否尝试恢复？`;
      restoreBar.classList.remove("hidden");
    } else {
      restoreBar.classList.add("hidden");
    }

    try {
      state.options = await apiRequest("/api/options");
      syncChatLimitsFromOptions();
      $("server-mode-label").textContent =
        state.options.method_version === "rule_only"
          ? "离线规则模式"
          : `LLM 模型模式 (${state.options.method_version})`;
    } catch (err) {
      if (err.status === 401) {
        setScreen("login");
      }
    }
  }

  async function tryAutoReconnectTab() {
    const saved = loadTabSession();
    if (!saved || !saved.roomCode || !saved.playerToken) return false;
    const urlParams = new URLSearchParams(window.location.search);
    const inviteCode = (urlParams.get("room") || "").trim().toUpperCase();
    if (inviteCode && inviteCode !== String(saved.roomCode).toUpperCase()) {
      return false;
    }
    try {
      const resp = await apiRequest(`/api/rooms/${encodeURIComponent(saved.roomCode)}/join`, {
        method: "POST",
        body: { player_token: saved.playerToken },
      });
      await enterRoomSession(resp, saved.nickname);
      return true;
    } catch (_) {
      try {
        sessionStorage.removeItem(SESSION_KEY);
      } catch (_) {}
      return false;
    }
  }

  async function bootstrapAfterAuth() {
    updateAuthBar();
    try {
      state.options = await apiRequest("/api/options");
      syncChatLimitsFromOptions();
    } catch (_) {}
    const restored = await tryAutoReconnectTab();
    if (!restored) {
      await showEntryScreen();
    }
  }

  // ---- Event Bindings ----

  function bindEvents() {
    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = $("login-error");
      errEl.classList.add("hidden");
      const btn = $("login-submit");
      btn.disabled = true;
      try {
        const res = await apiRequest("/api/auth/login", {
          method: "POST",
          body: {
            username: $("login-username").value.trim(),
            password: $("login-password").value,
          },
        });
        state.authenticated = true;
        state.username = res.username;
        $("login-password").value = "";
        await bootstrapAfterAuth();
      } catch (err) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      } finally {
        btn.disabled = false;
      }
    });

    $("logout-btn").addEventListener("click", async () => {
      try {
        await apiRequest("/api/auth/logout", { method: "POST", body: {} });
      } catch (_) {}
      resetRoomRuntime({ clearStorage: true });
      state.authenticated = false;
      state.username = null;
      updateAuthBar();
      setScreen("login");
    });

    $("restore-btn").addEventListener("click", async () => {
      const saved = loadLocalLastSession();
      if (!saved) return;
      try {
        const resp = await apiRequest(`/api/rooms/${encodeURIComponent(saved.roomCode)}/join`, {
          method: "POST",
          body: { player_token: saved.playerToken },
        });
        await enterRoomSession(resp, saved.nickname);
      } catch (err) {
        clearStoredRoomSession();
        $("restore-bar").classList.add("hidden");
        showToast(err.message || "原房间已关闭。", "error");
      }
    });

    $("restore-dismiss-btn").addEventListener("click", () => {
      clearStoredRoomSession();
      $("restore-bar").classList.add("hidden");
    });

    $("create-room-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const nickname = $("entry-nickname").value.trim();
      if (!nickname) {
        showToast("请先输入玩家昵称。", "error");
        $("entry-nickname").focus();
        return;
      }
      const btn = $("create-room-btn");
      btn.disabled = true;
      try {
        const resp = await apiRequest("/api/rooms", {
          method: "POST",
          body: {
            nickname,
            room_password: $("create-password").value || null,
          },
        });
        $("create-password").value = "";
        await enterRoomSession(resp, nickname);
        showToast(`房间 ${resp.room_code} 创建成功！`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    $("join-room-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const nickname = $("entry-nickname").value.trim();
      const code = $("join-code").value.trim().toUpperCase();
      if (!nickname) {
        showToast("请先输入玩家昵称。", "error");
        $("entry-nickname").focus();
        return;
      }
      if (code.length !== 6) {
        showToast("请输入 6 位房间码。", "error");
        $("join-code").focus();
        return;
      }
      const btn = $("join-room-btn");
      btn.disabled = true;
      try {
        const resp = await apiRequest(`/api/rooms/${encodeURIComponent(code)}/join`, {
          method: "POST",
          body: {
            nickname,
            room_password: $("join-password").value || null,
          },
        });
        $("join-password").value = "";
        await enterRoomSession(resp, nickname);
        showToast(`已加入房间 ${resp.room_code}！`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    $("copy-invite-btn").addEventListener("click", async () => {
      if (!state.roomCode) return;
      const inviteUrl = `${window.location.origin}/?room=${encodeURIComponent(state.roomCode)}`;
      try {
        await navigator.clipboard.writeText(inviteUrl);
        showToast(`已复制邀请链接（房间码 ${state.roomCode}）`, "ok");
      } catch (_) {
        showToast(`邀请链接：${inviteUrl}`, "info", 5000);
      }
    });

    $("leave-room-btn").addEventListener("click", async () => {
      if (!state.roomCode) return;
      const inGame = state.view && (state.view.status === "playing" || state.view.status === "paused_ai");
      if (inGame && !window.confirm("对局正在进行中，离开后你的座位将由 AI 托管（若无人留守则中止对局）。确定离开吗？")) {
        return;
      }
      try {
        await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/leave`, {
          method: "POST",
          body: {},
          usePlayerToken: true,
        });
      } catch (_) {}
      resetRoomRuntime({ clearStorage: true });
      const cleanUrl = new URL(window.location.href);
      cleanUrl.searchParams.delete("room");
      window.history.replaceState(null, "", cleanUrl.toString());
      await showEntryScreen();
    });

    $("claim-host-btn").addEventListener("click", async () => {
      if (!state.roomCode) return;
      try {
        const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/claim-host`, {
          method: "POST",
          body: {},
          usePlayerToken: true,
        });
        applyRoomView(view);
        showToast("你已接任房主！", "ok");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => patchConfig({ preset: btn.dataset.preset }));
    });

    $("temp-slider").addEventListener("input", () => {
      $("temp-value").textContent = Number($("temp-slider").value).toFixed(2);
    });
    $("temp-slider").addEventListener("change", () => {
      patchConfig({ temperature: Number($("temp-slider").value) });
    });

    $("randomize-seats-cb").addEventListener("change", () => {
      patchConfig({ randomize_seats: $("randomize-seats-cb").checked });
    });

    $("takeover-ai-select").addEventListener("change", () => {
      patchConfig({ takeover_ai_spec: $("takeover-ai-select").value });
    });

    $("start-game-btn").addEventListener("click", async () => {
      const btn = $("start-game-btn");
      btn.disabled = true;
      try {
        const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/start`, {
          method: "POST",
          body: {},
          usePlayerToken: true,
        });
        applyRoomView(view);
      } catch (err) {
        showToast(err.message, "error");
        btn.disabled = false;
      }
    });

    $("play-selected-btn").addEventListener("click", () => {
      if (!state.view || !state.view.game) return;
      const ownHand = state.view.game.own_hand || [];
      const selectedCards = [...state.selectedIndices]
        .filter((i) => i >= 0 && i < ownHand.length)
        .map((i) => ownHand[i]);
      const act = findMatchingPlayAction(state.view.game.legal_actions || [], selectedCards);
      if (!act) {
        showToast("所选牌组合不是合法动作。", "error");
        return;
      }
      submitActionId(act.action_id);
    });

    $("challenge-btn").addEventListener("click", () => {
      if (!state.view || !state.view.game) return;
      const chal = (state.view.game.legal_actions || []).find((a) => a.action_type === "CHALLENGE");
      if (!chal) return;
      submitActionId(chal.action_id);
    });

    $("resume-ai-btn").addEventListener("click", async () => {
      try {
        const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/resume-ai`, {
          method: "POST",
          body: {},
          usePlayerToken: true,
        });
        applyRoomView(view);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("rematch-btn").addEventListener("click", async () => {
      try {
        const view = await apiRequest(`/api/rooms/${encodeURIComponent(state.roomCode)}/rematch`, {
          method: "POST",
          body: {},
          usePlayerToken: true,
        });
        applyRoomView(view);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Floating room chat bindings
    $("chat-fab").addEventListener("click", () => setChatOpen(true));
    $("chat-close-btn").addEventListener("click", () => setChatOpen(false));
    $("chat-jump-btn").addEventListener("click", () => scrollChatToBottom());

    $("chat-messages").addEventListener("scroll", () => {
      const listEl = $("chat-messages");
      state.chatPinnedBottom = isChatNearBottom(listEl);
      if (state.chatPinnedBottom) {
        $("chat-jump-btn").classList.add("hidden");
      }
    });

    const chatInput = $("chat-input");
    chatInput.addEventListener("compositionstart", () => {
      state.chatComposing = true;
    });
    chatInput.addEventListener("compositionend", () => {
      state.chatComposing = false;
      state.chatCompositionEndedAt = performance.now();
      updateChatCharCount();
    });
    chatInput.addEventListener("input", () => {
      updateChatCharCount();
      clearChatError();
    });
    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && isImeActiveOrRecent(e)) {
        e.preventDefault();
      }
    });

    $("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      if (isImeActiveOrRecent(null)) return;
      sendChatMessage();
    });

    $("chat-panel").addEventListener("keydown", (e) => {
      if (e.key === "Escape" && state.chatOpen && !isImeActiveOrRecent(e)) {
        e.preventDefault();
        setChatOpen(false);
        $("chat-fab").focus();
      }
    });
  }

  async function init() {
    bindEvents();
    try {
      const auth = await apiRequest("/api/auth/status");
      state.authRequired = Boolean(auth.auth_required);
      state.authenticated = Boolean(auth.authenticated);
      state.username = auth.username || null;
      updateAuthBar();
      if (state.authRequired && !state.authenticated) {
        setScreen("login");
      } else {
        await bootstrapAfterAuth();
      }
    } catch (err) {
      showToast(`无法连接服务器：${err.message}`, "error", 0);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
