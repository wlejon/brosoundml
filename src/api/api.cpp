#include "api.h"
#include "host_soundml_internal.h"
#include "soundml_listen_internal.h"

#include "embed/embed_access.h"

#include <cstdio>
#include <filesystem>
#include <system_error>
#include <utility>

namespace brosoundml::api {

namespace {

std::function<std::string(const std::string&)>& pathResolver() {
    static std::function<std::string(const std::string&)> r;
    return r;
}

std::function<void(const std::string&)>& logHook() {
    static std::function<void(const std::string&)> h;
    return h;
}

broaudio::Engine*& audioEngineSlot() {
    static broaudio::Engine* e = nullptr;
    return e;
}

std::function<broaudio::Engine*()>& audioEngineProvider() {
    static std::function<broaudio::Engine*()> p;
    return p;
}

InferenceScheduler& schedulerSlot() {
    static InferenceScheduler s;
    return s;
}

}  // namespace

broaudio::Engine* audioEngine() {
    if (!audioEngineSlot() && audioEngineProvider()) audioEngineSlot() = audioEngineProvider()();
    return audioEngineSlot();
}

broaudio::Engine* existingAudioEngine() { return audioEngineSlot(); }

bool audioEngineOffered() { return audioEngineSlot() || audioEngineProvider(); }

const InferenceScheduler& inferenceScheduler() { return schedulerSlot(); }

void setAudioEngine(broaudio::Engine* engine) {
    audioEngineSlot() = engine;
    audioEngineProvider() = nullptr;
}

void setAudioEngineProvider(std::function<broaudio::Engine*()> provider) {
    audioEngineSlot() = nullptr;
    audioEngineProvider() = std::move(provider);
}

void setInferenceScheduler(InferenceScheduler scheduler) {
    schedulerSlot() = std::move(scheduler);
}

std::string resolvePath(const std::string& path) {
    auto& r = pathResolver();
    return r ? r(path) : path;
}

namespace {

std::string gatePath(std::string_view p) {
    std::filesystem::path fp(std::u8string(p.begin(), p.end()));
    std::error_code ec;
    std::filesystem::path abs = std::filesystem::absolute(fp, ec);
    if (ec) abs = fp;
    const std::u8string u = abs.lexically_normal().u8string();
    return std::string(u.begin(), u.end());
}

PathRefusal checkOne(ev::AccessKind kind, std::string_view p) {
    PathRefusal r;
    if (p.empty()) return r;
    r.path = gatePath(p);
    r.message = ev::checkAccess(kind, r.path);
    return r;
}

} // namespace

PathRefusal checkReadAccess(std::initializer_list<std::string_view> paths) {
    if (!ev::accessGateActive()) return {};
    for (std::string_view p : paths) {
        if (PathRefusal r = checkOne(ev::AccessKind::Read, p)) return r;
    }
    return {};
}

PathRefusal checkWriteAccess(std::string_view path) {
    if (!ev::accessGateActive()) return {};
    return checkOne(ev::AccessKind::Write, path);
}

Value throwRefusal(const PathRefusal& refusal) {
    return ev::throwAccessError(refusal.message, "EACCES", refusal.path);
}

void logInfo(const std::string& line) {
    auto& h = logHook();
    if (h) {
        h(line);
        return;
    }
    std::fprintf(stderr, "[INFO] %s\n", line.c_str());
}

void setPathResolver(std::function<std::string(const std::string&)> resolver) {
    pathResolver() = std::move(resolver);
}

void setLogHook(std::function<void(const std::string&)> hook) {
    logHook() = std::move(hook);
}

void tickSoundML() {
    tickAsyncJobs();
    tickWake();
    tickKws();
    tickGesture();
    tickVoiceAgent();
}

void tickSoundMLAsync() {
    tickAsyncJobs();
}

void shutdownSoundML() {
    shutdownAsyncJobs();
    // Tenants first (they detach from their streams — a scheduler barrier —
    // and release their rooted callbacks), then the streams and their
    // sources, while the audio engine and the scheduler are still alive.
    cleanupWake();
    cleanupKws();
    cleanupSense();
    cleanupGesture();
    cleanupVoiceAgent();
    shutdownListenHost();
}

void shutdownSoundMLAsync() {
    shutdownAsyncJobs();
}

namespace {

// The `bro` root of the calling thread's realm, created and registered when
// the host has not published one, then the installers over it. `compute`
// leaves out the listen tenants (api.h: installSoundMLCompute).
void installSoundMLOnto(bool compute) {
    // Every Value below that outlives an allocating call rides in a
    // Persistent (embed.h GC contract): getProperty, createObject,
    // registerGlobal and setProperty may each move everything.
    ev::Persistent globalRoot;
    {
        auto gt = ev::globalValue("globalThis");
        if (gt.found && ev::isObject(gt.value)) globalRoot.set(gt.value);
    }

    ev::Persistent broRoot;
    {
        auto bg = ev::globalValue("bro");
        if (bg.found && ev::isObject(bg.value)) broRoot.set(bg.value);
    }
    if (!ev::isObject(broRoot.get()) && ev::isObject(globalRoot.get())) {
        Value candidate = ev::getProperty(globalRoot.get(), "bro");
        if (ev::isObject(candidate)) broRoot.set(candidate);
    }
    if (!ev::isObject(broRoot.get())) {
        broRoot.set(ev::createObject());
        ev::registerGlobal("bro", broRoot.get());
        if (ev::isObject(globalRoot.get())) {
            ev::setProperty(globalRoot.get(), "bro", broRoot.get());
        }
    }

    ObjectBuilder bro(broRoot.get());

    installAsyncHandleClass();

    // Mount the audio/voice AI subsystems onto bro
    installStt(bro);
    installTts(bro);
    installDiar(bro);
    installRave(bro);
    installMusic(bro);
    installEar(bro);
    installVoiceAgent(bro);
    if (!compute) {
        installWake(bro);
        installKws(bro);
        installSense(bro);
        installGesture(bro);
        installListen(bro);
    }

    // Keep updated bro global
    ev::registerGlobal("bro", bro.get());
    if (!ev::isUndefined(globalRoot.get())) {
        ev::setProperty(globalRoot.get(), "bro", bro.get());
    }
}

}  // namespace

void installSoundML() {
    installSoundMLOnto(/*compute=*/false);
}

void installSoundMLCompute() {
    installSoundMLOnto(/*compute=*/true);
}

} // namespace brosoundml::api
