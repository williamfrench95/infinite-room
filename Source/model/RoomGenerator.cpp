#include "RoomGenerator.h"
#include "IRAnalysis.h"
#include "IRConditioner.h"
#include "IRResampler.h"
#include "ModelFile.h"
#include <algorithm>

namespace
{
    constexpr int    kPollMs   = 50;
    constexpr double kMinGapMs = 100.0;
    constexpr int    kDisplayPoints = 400;
}

RoomGenerator::RoomGenerator(RoomConvolver& c, const ParameterValues& p)
    : convolver(c), controls(p), modelFile(modelfile::find())
{
    startTimer(kPollMs);
}

RoomGenerator::~RoomGenerator()
{
    stopTimer();
    if (loader.joinable()) loader.join();
}

//==============================================================================
void RoomGenerator::setModelFile(const juce::File& file) { modelFile = file; }

void RoomGenerator::prepare(double hostSampleRate)
{
    hostRate.store(hostSampleRate);
    if (engine.isLoaded())
        forceUpdate();
    else if (! loading.exchange(true))
    {
        if (loader.joinable()) loader.join();
        setStatus("Loading " + modelFile.getFileName() + "...");
        loader = std::thread([this] { loadModel(); });
    }
}

void RoomGenerator::loadModel()
{
    const bool loaded = engine.load(modelFile);
    setStatus(loaded ? juce::String() : "Fallback reverb: " + engine.getError());
    if (loaded) forceUpdate();
    loading.store(false);
}

void RoomGenerator::forceUpdate()
{
    updateForced.store(true);
    updateRequested.store(true);
}

//==============================================================================
bool RoomGenerator::Job::sameConditioning(const Job& o) const
{
    return std::abs(hostRate - o.hostRate) < 0.5
        && std::abs(damping - o.damping) < 1.0e-4f
        && reverse == o.reverse;
}

RoomGenerator::Job RoomGenerator::readControls() const
{
    const auto c = controls.roomControls();
    Job job;
    job.room     = ir::mapKnobsToRoom(c.knobs);
    job.features = ir::roomToFeatures(job.room);
    job.damping  = c.damping;
    job.reverse  = c.reverse;
    job.hostRate = hostRate.load();
    return job;
}

void RoomGenerator::hiResTimerCallback()
{
    convolver.collectGarbage();
    if (! engine.isLoaded() || loading.load() || generating.load()) return;

    const double now = juce::Time::getMillisecondCounterHiRes();
    if (now - lastStartMs < kMinGapMs || ! updateRequested.exchange(false)) return;
    lastStartMs = now;

    const bool forced = updateForced.exchange(false);
    const Job  job    = readControls();
    const bool sameFeatures = ! forced && lastJob.has_value() && ir::featuresEqual(lastJob->features, job.features);
    if (sameFeatures && lastJob->sameConditioning(job)) return;
    lastJob = job;

    juce::AudioBuffer<float> cached;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        requestedRoom = job.room;
        if (sameFeatures) cached = networkOutput;
    }
    if (cached.getNumSamples() > 0)
    {
        finish(std::move(cached), job);
        return;
    }

    generating.store(true);
    engine.generate(job.features, [this, job](juce::AudioBuffer<float> output)
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            networkOutput = output;
        }
        if (output.getNumSamples() > 0) finish(std::move(output), job);
        generating.store(false);
    });
}

void RoomGenerator::finish(juce::AudioBuffer<float> ir, const Job& job)
{
    const auto& room = job.room;
    const auto conditioned = ir::condition(ir, kModelRate, { job.damping, room.t60, ir::roomVolume(room.width, room.length, room.height) });
    if (job.reverse) ir.reverse(0, ir.getNumSamples());

    Info newInfo { room, conditioned.t60, conditioned.tailStartSeconds, ir::decayCurveDb(ir, kModelRate, kDisplayPoints) };
    {
        const std::lock_guard<std::mutex> lock(mutex);
        info = std::move(newInfo);
    }

    if (std::abs(job.hostRate - hostRate.load()) > 0.5) return;   // the host changed rate meanwhile; a new job is waiting
    convolver.queueRoom(convolver.buildRoom(ir::resample(ir, kModelRate, job.hostRate)));
    roomReady.store(true);
    generation.fetch_add(1);

    juce::Logger::writeToLog(juce::String::formatted("Room %.1f x %.1f x %.1f m, T60 asked %.2f s, measured %.2f s",
                                                     room.width, room.length, room.height, room.t60, conditioned.t60));
}

//==============================================================================
juce::String RoomGenerator::getProviderName() const
{
    return engine.isLoaded() ? engine.getProviderName() : juce::String("none");
}

void RoomGenerator::setStatus(const juce::String& s)
{
    const std::lock_guard<std::mutex> lock(mutex);
    status = s;
}

juce::String RoomGenerator::getStatus() const
{
    const std::lock_guard<std::mutex> lock(mutex);
    return status;
}

RoomGenerator::Info RoomGenerator::getInfo() const
{
    const std::lock_guard<std::mutex> lock(mutex);
    return info;
}

ir::Room RoomGenerator::getRequestedRoom() const
{
    const std::lock_guard<std::mutex> lock(mutex);
    return requestedRoom;
}
