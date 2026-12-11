local tracked = nil
local nextSample = 0
local nextPlayerSample = 0
local roundSeed = 0
local observer = nil
local nextFollowSample = 0
local mapname = ""
-- Round result: last valid sess.sessionTeam (1 Axis / 2 Allies) of the tracked Hikari slot this
-- round, and a once-per-InitGame latch. Both reset in et_InitGame (new map and map_restart).
local roundTeam = 0
local resultSent = false

local function currentMap()
    return (string.lower(tostring(et.trap_Cvar_Get("mapname") or "")):gsub("[^%w_]", ""))
end

local function fact(kind, fields)
    et.G_Print("HIKARI_EVENT " .. kind .. " " .. fields .. "\n")
end

local function slotName(slot)
    if slot == nil then return "" end
    local ui = et.trap_GetUserinfo(slot)
    if not ui or ui == "" then return "" end
    return et.Info_ValueForKey(ui, "name") or ""
end

local function refreshSlots()
    if tracked ~= nil and slotName(tracked) ~= "Hikari" then
        tracked = nil
    end
    if observer ~= nil and slotName(observer) ~= "HikariObserver" then
        observer = nil
    end
    if tracked == nil or observer == nil then
        local slots = tonumber(et.trap_Cvar_Get("sv_maxclients")) or 20
        for slot = 0, slots - 1 do
            local name = slotName(slot)
            if name == "Hikari" then tracked = slot end
            if name == "HikariObserver" then observer = slot end
        end
    end
end

local function noteTeam(slot)
    if slot == nil then return end
    local team = et.gentity_get(slot, "sess.sessionTeam")
    if team == 1 or team == 2 then roundTeam = team end
end

-- CS_MULTI_MAPWINNER "w" is written only by the map script (wm_setwinner): "0" Axis, "1" Allies.
-- A missing key would read as 0 (Axis) in C, so only the exact raw strings count as known.
local function mapWinner()
    local cs = et.trap_GetConfigstring(et.CS_MULTI_MAPWINNER or 14)
    if type(cs) ~= "string" or cs == "" then return nil end
    local w = et.Info_ValueForKey(cs, "w")
    if w == "0" then return 0 end
    if w == "1" then return 1 end
    return nil
end

-- Observe only: never changes gamestate or the map, so the native ExitLevel "vstr nextmap" runs as before.
local function checkRoundResult(levelTime)
    if resultSent then return end
    if (tonumber(et.trap_Cvar_Get("gamestate")) or -1) ~= 3 then return end
    local w = mapWinner()
    if w == nil then return end
    refreshSlots()
    noteTeam(tracked)
    resultSent = true
    fact("round_result", ("time=%d map=%s w=%d winner=%d team=%d"):format(levelTime, mapname, w, w + 1, roundTeam))
end

local function roundSecondsLeft(levelTime)
    local cs = et.CS_LEVEL_START_TIME or 11
    local start = tonumber(et.trap_GetConfigstring(cs))
    local limit = tonumber(et.trap_Cvar_Get("timelimit")) or 0
    if start ~= nil and start >= 0 and limit > 0 and levelTime >= start then
        return math.max(0, math.floor(limit * 60 - (levelTime - start) / 1000))
    end
    return -1
end

function et_InitGame(levelTime, randomSeed, restart)
    tracked = nil
    observer = nil
    nextSample = 0
    nextPlayerSample = 0
    roundSeed = randomSeed or 0
    nextFollowSample = 0
    roundTeam = 0
    resultSent = false
    et.RegisterModname("Hikari local telemetry proof")
    mapname = currentMap()
    fact("match_init", "time=" .. levelTime .. " map=" .. mapname)
end

function et_ClientBegin(clientNum)
    local name = slotName(clientNum)
    if name == "Hikari" then
        tracked = clientNum
        noteTeam(clientNum)
        fact("player_ready", "slot=" .. clientNum)
    elseif name == "HikariObserver" then
        observer = clientNum
    end
end

function et_ClientDisconnect(clientNum)
    if tracked == clientNum then
        fact("player_left", "slot=" .. clientNum)
        tracked = nil
    end
    if observer == clientNum then
        observer = nil
    end
end

-- Display name without ET color codes, as Q_CleanStr does: "^" followed by any character other than
-- NUL or "^" that is graphic (or a non-ASCII byte) is a color code; then only printable ASCII is kept.
local function cleanName(name)
    local out, i, n = {}, 1, #name
    while i <= n do
        local c = name:byte(i)
        local nxt = name:byte(i + 1)
        if c == 94 and nxt ~= nil and nxt ~= 94 and (nxt >= 128 or (nxt > 32 and nxt < 127)) then
            i = i + 2
        else
            if c >= 32 and c <= 126 then out[#out + 1] = string.char(c) end
            i = i + 1
        end
    end
    return table.concat(out)
end

-- A name field that can never break the space-separated key=value line: "%", whitespace and "=" are
-- percent-encoded (the Python reader decodes them). Empty when the world did it.
local function nameField(slot)
    local maxClients = tonumber(et.trap_Cvar_Get("sv_maxclients")) or 64
    if slot == nil or slot < 0 or slot >= maxClients then return "" end
    local name = cleanName(slotName(slot)):sub(1, 36)
    return (name:gsub("[%%%s=]", function(ch) return ("%%%02X"):format(ch:byte()) end))
end

local function teamOf(slot)
    local maxClients = tonumber(et.trap_Cvar_Get("sv_maxclients")) or 64
    if slot == nil or slot < 0 or slot >= maxClients then return -1 end
    local team = et.gentity_get(slot, "sess.sessionTeam")
    if team == 1 or team == 2 then return team end
    return -1
end

function et_Obituary(victim, killer, meansOfDeath)
    if tracked ~= nil and (victim == tracked or killer == tracked) then
        -- The first four fields are unchanged for older readers; names stay last because they are text.
        fact("combat", ("slot=%d victim=%d killer=%d means=%d victim_team=%d killer_team=%d victim_name=%s killer_name=%s")
            :format(tracked, victim, killer, meansOfDeath, teamOf(victim), teamOf(killer),
                nameField(victim), nameField(killer)))
    end
end

function et_RunFrame(levelTime)
    checkRoundResult(levelTime)
    if levelTime >= nextSample then
        nextSample = levelTime + 3000
        if mapname == "" then mapname = currentMap() end
        fact("map_state", ("time=%d map=%s state=%d"):format(levelTime, mapname,
            tonumber(et.trap_Cvar_Get("gamestate")) or -1))
        refreshSlots()
    end
    if levelTime >= nextPlayerSample then
        nextPlayerSample = levelTime + 1000
        if tracked ~= nil then
            local origin = et.gentity_get(tracked, "ps.origin")
            local health = et.gentity_get(tracked, "health")
            local class = et.gentity_get(tracked, "sess.playerType")
            local latch = et.gentity_get(tracked, "sess.latchPlayerType")
            local team = et.gentity_get(tracked, "sess.sessionTeam")
            if team == 1 or team == 2 then roundTeam = team end
            if type(origin) == "table" and type(health) == "number" then
                local left = roundSecondsLeft(levelTime)
                local weapon, reserve, clip = -1, -1, -1
                if health > 0 then
                    if et.GetCurrentWeapon then
                        weapon, reserve, clip = et.GetCurrentWeapon(tracked)
                    else
                        weapon = et.gentity_get(tracked, "ps.weapon")
                    end
                end
                fact("player_position",
                    ("time=%d slot=%d x=%.1f y=%.1f z=%.1f health=%d class=%d latch=%d round_left=%d team=%d map=%s weapon=%d reserve=%d clip=%d seed=%d")
                    :format(levelTime, tracked, origin[1], origin[2], origin[3], health,
                        class or -1, latch or -1, left, team or -1, mapname,
                        weapon or -1, reserve or -1, clip or -1, roundSeed))
            end
        end
    end

    if observer == nil or tracked == nil then return end
    if et.gentity_get(observer, "sess.sessionTeam") ~= 3 then return end
    local following = et.gentity_get(observer, "sess.spectatorState") == 2 and
        et.gentity_get(observer, "sess.spectatorClient") == tracked
    if not following then
        if et.gentity_get(tracked, "health") <= 0 then return end
        et.gentity_set(observer, "sess.spectatorClient", tracked)
        et.gentity_set(observer, "sess.spectatorState", 2)
    end
    if levelTime >= nextFollowSample then
        nextFollowSample = levelTime + 3000
        fact("spectator_follow", ("observer=%d target=%d"):format(observer, tracked))
    end
end
