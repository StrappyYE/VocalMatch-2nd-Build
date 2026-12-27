#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;

constexpr int bands = 31, order = 12, N = 1 << order, taps = 2048;
static float bandHz (int i) { return 20.0f * std::pow (2.0f, i / 3.0f); }

struct Profile { std::array<float, bands> db {}; float crest = 0; bool ok = false; };

// Average tone and punch of the parts where someone is actually singing
static Profile analyse (const float* x, int len, double sr)
{
    Profile p;
    dsp::FFT fft (order);
    dsp::WindowingFunction<float> win (N, dsp::WindowingFunction<float>::hann);
    float loudest = 0;
    for (int s = 0; s + N <= len; s += N / 2)
    {
        float e = 0; for (int i = 0; i < N; ++i) e += x[s + i] * x[s + i];
        loudest = jmax (loudest, std::sqrt (e / N));
    }
    if (loudest < 1.0e-4f) return p;

    std::vector<double> power (N / 2, 0.0);
    std::vector<float> f (2 * N);
    double crest = 0; int frames = 0;
    for (int s = 0; s + N <= len; s += N / 2)
    {
        float e = 0, peak = 0;
        for (int i = 0; i < N; ++i) { f[i] = x[s + i]; e += f[i] * f[i]; peak = jmax (peak, std::abs (f[i])); }
        const float rms = std::sqrt (e / N);
        if (rms < loudest * 0.1f) continue; // skip silence
        std::fill (f.begin() + N, f.end(), 0.0f);
        win.multiplyWithWindowingTable (f.data(), N);
        fft.performFrequencyOnlyForwardTransform (f.data());
        for (int k = 0; k < N / 2; ++k) power[k] += f[k] * f[k] / (e + 1.0e-9f);
        crest += Decibels::gainToDecibels (peak / rms); ++frames;
    }
    for (int b = 0; b < bands; ++b)
    {
        const int lo = jlimit (1, N / 2 - 1, int (bandHz (b) * 0.89f * N / sr));
        const int hi = jlimit (lo + 1, N / 2, int (bandHz (b) * 1.12f * N / sr) + 1);
        double sum = 0; for (int k = lo; k < hi; ++k) sum += power[k];
        p.db[b] = float (10.0 * std::log10 (sum / ((hi - lo) * frames) + 1.0e-12));
    }
    p.crest = float (crest / frames);
    p.ok = true;
    return p;
}

class VocalMatch : public AudioProcessor
{
public:
    AudioParameterFloat *amount, *comp, *verb;
    Profile ref, mine;
    std::array<float, bands> curve {};
    std::atomic<bool> learning { false };
    std::atomic<int> recorded { 0 };
    std::atomic<float> squeeze { 0 };

    VocalMatch() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo())
                                                    .withOutput ("Out", AudioChannelSet::stereo()))
    {
        addParameter (amount = new AudioParameterFloat ({ "amount", 1 }, "EQ Match", 0.0f, 1.0f, 0.7f));
        addParameter (comp   = new AudioParameterFloat ({ "comp", 1 }, "Compression", 0.0f, 1.0f, 0.4f));
        addParameter (verb   = new AudioParameterFloat ({ "verb", 1 }, "Reverb", 0.0f, 1.0f, 0.15f));
    }

    void prepareToPlay (double sr, int block) override
    {
        rate = sr;
        dsp::ProcessSpec spec { sr, (uint32) block, 2 };
        conv.prepare (spec); compressor.prepare (spec); reverb.prepare (spec);
        compressor.setAttack (8.0f); compressor.setRelease (90.0f);
        capture.setSize (1, int (sr * 30)); recorded = 0; learning = false;
        setLatencySamples (taps / 2);
        rebuild();
    }

    // Turn the band curve into a linear-phase EQ filter
    void rebuild()
    {
        dsp::FFT fft (11);
        std::vector<float> f (2 * taps, 0.0f);
        for (int k = 0; k <= taps / 2; ++k)
        {
            const float hz = jmax (20.0f, float (k * rate / taps));
            const float pos = jlimit (0.0f, bands - 1.001f, 3.0f * std::log2 (hz / 20.0f));
            const int i = int (pos);
            const float db = curve[i] + (pos - i) * (curve[i + 1] - curve[i]);
            f[2 * k] = Decibels::decibelsToGain (db * lastAmount);
        }
        fft.performRealOnlyInverseTransform (f.data());
        AudioBuffer<float> ir (1, taps);
        for (int n = 0; n < taps; ++n)
        {
            const float w = 0.5f - 0.5f * std::cos (MathConstants<float>::twoPi * n / taps);
            ir.setSample (0, n, f[(n + taps / 2) % taps] * w);
        }
        conv.loadImpulseResponse (std::move (ir), rate, dsp::Convolution::Stereo::no,
                                  dsp::Convolution::Trim::no, dsp::Convolution::Normalise::no);
    }

    void match()
    {
        if (! (ref.ok && mine.ok)) return;
        float mean = 0;
        for (int b = 0; b < bands; ++b) mean += (ref.db[b] - mine.db[b]) / bands;
        for (int b = 0; b < bands; ++b)
            curve[b] = (bandHz (b) < 70 || bandHz (b) > 17000) ? 0.0f
                     : jlimit (-12.0f, 12.0f, ref.db[b] - mine.db[b] - mean);
        squeeze = jlimit (0.0f, 1.0f, (mine.crest - ref.crest) / 8.0f);
        *comp = jmax (0.1f, squeeze.load());
        rebuild();
    }

    void updateAmount() { if (std::abs (amount->get() - lastAmount) > 0.01f) { lastAmount = amount->get(); rebuild(); } }

    bool loadReference (const File& file)
    {
        AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<AudioFormatReader> r (fm.createReaderFor (file));
        if (r == nullptr) return false;
        const int len = (int) jmin (r->lengthInSamples, (int64) (r->sampleRate * 300));
        AudioBuffer<float> b (2, len);
        r->read (&b, 0, len, 0, true, true);
        b.addFrom (0, 0, b, 1, 0, len); b.applyGain (0, 0, len, 0.5f);
        ref = analyse (b.getReadPointer (0), len, r->sampleRate);
        match();
        return ref.ok;
    }

    void startLearning() { recorded = 0; learning = true; }
    bool finishLearning()
    {
        learning = false;
        mine = analyse (capture.getReadPointer (0), recorded.load(), rate);
        match();
        return mine.ok;
    }

    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals nd;
        if (learning)
        {
            const int at = recorded, n = jmin (buf.getNumSamples(), capture.getNumSamples() - at);
            if (n > 0) { capture.copyFrom (0, at, buf, 0, 0, n); recorded = at + n; }
            return; // pass dry signal while listening
        }
        dsp::AudioBlock<float> block (buf);
        dsp::ProcessContextReplacing<float> ctx (block);
        conv.process (ctx);
        const float c = comp->get();
        compressor.setThreshold (-10.0f - 20.0f * c);
        compressor.setRatio (1.0f + 5.0f * c);
        compressor.process (ctx);
        buf.applyGain (Decibels::decibelsToGain (8.0f * c)); // make-up gain
        Reverb::Parameters rp;
        rp.roomSize = 0.5f; rp.damping = 0.5f;
        rp.wetLevel = verb->get() * 0.33f; rp.dryLevel = 0.5f;
        reverb.setParameters (rp);
        reverb.process (ctx);
    }

    void getStateInformation (MemoryBlock& d) override
    {
        MemoryOutputStream o (d, false);
        for (auto v : curve) o.writeFloat (v);
        o.writeFloat (amount->get()); o.writeFloat (comp->get()); o.writeFloat (verb->get());
    }
    void setStateInformation (const void* d, int size) override
    {
        if (size < int ((bands + 3) * sizeof (float))) return;
        MemoryInputStream in (d, (size_t) size, false);
        for (auto& v : curve) v = in.readFloat();
        *amount = in.readFloat(); *comp = in.readFloat(); *verb = in.readFloat();
        lastAmount = amount->get();
        rebuild();
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "VocalMatch"; }
    void releaseResources() override {}
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainInputChannelSet() == AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }

private:
    double rate = 44100;
    float lastAmount = 0.7f;
    AudioBuffer<float> capture;
    dsp::Convolution conv;
    dsp::Compressor<float> compressor;
    dsp::Reverb reverb;
};

class Editor : public AudioProcessorEditor, private Timer
{
public:
    Editor (VocalMatch& v) : AudioProcessorEditor (v), p (v)
    {
        for (auto* c : std::initializer_list<Component*> { &load, &learn, &status }) addAndMakeVisible (c);
        AudioParameterFloat* params[] = { p.amount, p.comp, p.verb };
        for (int i = 0; i < 3; ++i)
        {
            auto& s = knob[i];
            s.setSliderStyle (Slider::LinearHorizontal);
            addAndMakeVisible (s);
            link[i] = std::make_unique<SliderParameterAttachment> (*params[i], s);
            name[i].setText (params[i]->getName (32), dontSendNotification);
            addAndMakeVisible (name[i]);
        }
        status.setText ("1) Load a reference  2) Learn your vocal", dontSendNotification);
        load.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> ("Pick an acapella", File(), "*.mp3;*.wav");
            chooser->launchAsync (FileBrowserComponent::openMode | FileBrowserComponent::canSelectFiles,
                [this] (const FileChooser& fc)
                {
                    if (fc.getResult() == File()) return;
                    status.setText (p.loadReference (fc.getResult()) ? "Reference loaded" : "Couldn't read that file",
                                    dontSendNotification);
                });
        };
        learn.onClick = [this]
        {
            if (! p.learning) { p.startLearning(); learn.setButtonText ("Stop learning");
                                status.setText ("Play your vocal for 10-30 s", dontSendNotification); return; }
            const bool ok = p.finishLearning();
            learn.setButtonText ("Learn my vocal");
            status.setText (! ok ? "Heard nothing, try again" : p.ref.ok ? "Matched!" : "Now load a reference",
                            dontSendNotification);
        };
        setSize (420, 230);
        startTimerHz (5);
    }
    void paint (Graphics& g) override { g.fillAll (Colour (0xff1d1f24)); }
    void resized() override
    {
        auto r = getLocalBounds().reduced (12);
        auto top = r.removeFromTop (36);
        load.setBounds (top.removeFromLeft (195)); learn.setBounds (top.removeFromRight (195));
        status.setBounds (r.removeFromTop (32));
        for (int i = 0; i < 3; ++i)
        {
            auto row = r.removeFromTop (40);
            name[i].setBounds (row.removeFromLeft (100)); knob[i].setBounds (row);
        }
    }
private:
    void timerCallback() override { p.updateAmount(); }
    VocalMatch& p;
    TextButton load { "Load reference MP3" }, learn { "Learn my vocal" };
    Label status, name[3];
    Slider knob[3];
    std::unique_ptr<SliderParameterAttachment> link[3];
    std::unique_ptr<FileChooser> chooser;
};

AudioProcessorEditor* VocalMatch::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new VocalMatch(); }
