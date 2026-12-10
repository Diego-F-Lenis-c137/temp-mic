#include "iot_net.h"

#include <WiFi.h>
#include <ESPmDNS.h>
#include <WebServer.h>
#include <Preferences.h>
#include <esp_heap_caps.h>

#if __has_include("secrets.h")
#include "secrets.h"
#endif

#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif
#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD ""
#endif

namespace {

constexpr const char *kHostname = "babe-audio";
constexpr const char *kFirmware = "0.2";
constexpr const char *kSetupAp = "babe-audio-setup";
constexpr const char *kSetupPass = "babenitor";

WebServer server(80);
Preferences prefs;

portMUX_TYPE g_lock = portMUX_INITIALIZER_UNLOCKED;
IotStatus g_status = {false, false, 0.0f, false, 0.0f, false, "quiet", "", 0.0f, 0};
bool g_apMode = false;

const char *modeName(wifi_mode_t mode) {
    switch (mode) {
        case WIFI_MODE_STA: return "STA";
        case WIFI_MODE_AP: return "AP";
        case WIFI_MODE_APSTA: return "AP+STA";
        default: return "OFF";
    }
}

void sendJson(int code, const String &body) {
    server.sendHeader("Cache-Control", "no-store");
    server.sendHeader("Connection", "close");
    server.send(code, "application/json", body);
}

IotStatus snapshot() {
    portENTER_CRITICAL(&g_lock);
    IotStatus copy = g_status;
    portEXIT_CRITICAL(&g_lock);
    return copy;
}

void handleInfo() {
    String body = F("{\"type\":\"audio\",\"name\":\"");
    body += kHostname;
    body += F("\",\"fw\":\"");
    body += kFirmware;
    body += F("\"}");
    sendJson(200, body);
}

void handleStatus() {
    IotStatus s = snapshot();
    uint32_t age = s.valid ? (millis() - s.updatedAtMs) : 0xFFFFFFFFu;

    String body = "{";
    body += F("\"temperature_c\":");
    if (s.hasTemperature) body += String(s.temperatureC, 1);
    else body += F("null");
    body += F(",\"humidity\":null,\"sound_db\":");
    if (s.hasSoundDb) body += String(s.soundDb, 1);
    else body += F("null");
    body += F(",\"sound_state\":\"");
    body += s.valid ? s.soundState : "quiet";
    body += F("\",\"crying\":");
    body += (s.valid && s.crying) ? "true" : "false";
    body += F(",\"confidence\":");
    body += String(s.valid ? s.confidence : 0.0f, 3);
    body += F(",\"class\":\"");
    body += s.valid ? s.topClass : "";
    body += F("\",\"age_ms\":");
    body += String((unsigned long)age);
    body += "}";
    sendJson(200, body);
}

void handleUpdateCreds() {
    String ssid = server.arg("ssid");
    String password = server.arg("password");
    if (ssid.isEmpty()) {
        sendJson(400, F("{\"status\":\"error\",\"error\":\"ssid required\"}"));
        return;
    }
    prefs.begin("wifi", false);
    prefs.putString("ssid", ssid);
    prefs.putString("password", password);
    prefs.end();
    sendJson(200, F("{\"status\":\"ok\"}"));
    delay(250);
    ESP.restart();
}

void handleNotFound() {
    sendJson(404, F("{\"error\":\"not found\"}"));
}

void startServer() {
    server.on("/info", HTTP_GET, handleInfo);
    server.on("/status", HTTP_GET, handleStatus);
    server.on("/update-creds", HTTP_POST, handleUpdateCreds);
    server.onNotFound(handleNotFound);
    server.begin();
}

void startMdns() {
    MDNS.end();
    if (!MDNS.begin(kHostname)) {
        Serial.println("mDNS start failed");
        return;
    }
    MDNS.addService("http", "tcp", 80);
    MDNS.addService("babenitor", "tcp", 80);
    MDNS.addServiceTxt("babenitor", "tcp", "type", "audio");
    MDNS.addServiceTxt("babenitor", "tcp", "fw", kFirmware);
    Serial.printf("mDNS: http://%s.local/ (_babenitor._tcp, type=audio)\n", kHostname);
}

void startStation(const String &ssid, const String &password) {
    if (!ssid.isEmpty()) {
        WiFi.mode(WIFI_STA);
        WiFi.setHostname(kHostname);
        WiFi.begin(ssid.c_str(), password.c_str());

        Serial.printf("Wi-Fi: joining \"%s\"", ssid.c_str());
        const uint32_t deadline = millis() + 15000;
        while (WiFi.status() != WL_CONNECTED && (int32_t)(deadline - millis()) > 0) {
            delay(500);
            Serial.print('.');
        }
        Serial.println();
    }

    if (!ssid.isEmpty() && WiFi.status() == WL_CONNECTED) {
        g_apMode = false;
        Serial.printf("Wi-Fi: connected, IP %s\n", WiFi.localIP().toString().c_str());
        startMdns();
        return;
    }

    Serial.println("Wi-Fi: no connection, opening setup AP");
    WiFi.disconnect(true);
    WiFi.mode(WIFI_AP);
    WiFi.softAPConfig(IPAddress(192, 168, 0, 1), IPAddress(192, 168, 0, 1),
                      IPAddress(255, 255, 255, 0));
    WiFi.softAP(kSetupAp, kSetupPass);
    g_apMode = true;
    Serial.printf("Setup AP \"%s\" (pass \"%s\") at http://192.168.0.1/\n", kSetupAp, kSetupPass);
}

}  // namespace

void iotNetBegin() {
    String ssid, password;
    prefs.begin("wifi", true);
    ssid = prefs.getString("ssid", "");
    password = prefs.getString("password", "");
    prefs.end();

    if (ssid.isEmpty()) {
        ssid = WIFI_SSID;
        password = WIFI_PASSWORD;
    }

    if (ssid.isEmpty()) {
        Serial.println("No saved Wi-Fi; use the setup AP + POST /update-creds");
        startStation("", "");
    } else {
        startStation(ssid, password);
    }

    startServer();
    Serial.printf("HTTP server on port 80 (%s)\n", modeName(WiFi.getMode()));
}

void iotNetLoop() {
    server.handleClient();

    if (g_apMode || WiFi.getMode() == WIFI_MODE_AP) return;

    static uint32_t lastCheck = 0;
    static uint32_t downSince = 0;
    uint32_t now = millis();
    if (now - lastCheck < 2000) return;
    lastCheck = now;

    if (WiFi.status() == WL_CONNECTED) {
        downSince = 0;
        return;
    }
    if (downSince == 0) downSince = now;
    if (now - downSince > 10000) {
        Serial.println("Wi-Fi lost, reconnecting");
        WiFi.disconnect();
        WiFi.reconnect();
        downSince = now;
        startMdns();
    }
}

void iotNetPublish(const IotStatus &status) {
    portENTER_CRITICAL(&g_lock);
    g_status = status;
    g_status.updatedAtMs = millis();
    portEXIT_CRITICAL(&g_lock);
}

bool iotNetConnected() {
    return g_apMode || WiFi.status() == WL_CONNECTED;
}

IPAddress iotNetAddress() {
    return g_apMode ? WiFi.softAPIP() : WiFi.localIP();
}
