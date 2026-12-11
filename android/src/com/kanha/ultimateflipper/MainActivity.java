package com.kanha.ultimateflipper;

import android.animation.ArgbEvaluator;
import android.animation.ValueAnimator;
import android.content.Context;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.BlurMaskFilter;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffColorFilter;
import android.graphics.PorterDuffXfermode;
import android.graphics.RadialGradient;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.Shader;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.SystemClock;
import android.text.Spannable;
import android.text.SpannableStringBuilder;
import android.text.style.ForegroundColorSpan;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.util.Base64;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.view.animation.LinearInterpolator;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.ArrayList;
import java.util.Random;
import java.util.TimeZone;

public class MainActivity extends Activity {

    private static final int BG = Color.rgb(7, 10, 15);
    private static final int INPUT_BG = Color.rgb(11, 17, 25);
    private static final int LINE = Color.rgb(29, 40, 55);
    private static final int TXT = Color.rgb(248, 250, 252);
    private static final int MUTED = Color.rgb(139, 155, 176);
    private static final int GREEN = Color.rgb(74, 222, 128);
    private static final int GREEN_DARK = Color.rgb(47, 190, 105);
    private static final int RED = Color.rgb(248, 113, 113);
    private static final int AMBER = Color.rgb(251, 191, 36);
    private static final int CYAN = Color.rgb(34, 211, 238);
    private static final int BLUE = Color.rgb(96, 165, 250);
    private static final int VIOLET = Color.rgb(167, 139, 250);
    private static final int PINK = Color.rgb(244, 114, 182);
    private static final int ORANGE = Color.rgb(251, 146, 60);

    private static final String MODE_AGENT = "agent";
    private static final String MODE_GITHUB = "github";
    private static final String OWNER_REPO = "/actions/runs";

    private SharedPreferences prefs;
    private SecureStore secure;
    private String mode = MODE_AGENT;

    private WebView web;
    private ScrollView setup;
    private View githubRoot;
    private EditText serverInput;
    private EditText tokenInput;
    private EditText ownerInput;
    private EditText repoInput;
    private EditText patInput;
    private EditText loginInput;
    private EditText passwordInput;
    private EditText mt5ServerInput;
    private TextView setupSub;
    private TextView errorView;
    private TextView modeAgent;
    private TextView modeGithub;
    private Button connectButton;
    private ProgressBar progress;
    private LinearLayout agentBox;
    private LinearLayout githubBox;

    private TextView ghStatus;
    private TextView ghProcess;
    private TextView ghProcessSub;
    private TextView ghProcessReason;
    private TextView ghProcessChips;
    private LinearLayout processCard;
    private View processAccent;
    private PulseLine processPulse;
    private TextView ghEquity;
    private TextView ghAi;
    private TextView ghRegime;
    private TextView ghAvg;
    private TextView ghVolume;
    private TextView ghDrawdown;
    private TextView ghPending;
    private TextView ghWinRate;
    private TextView ghMult;
    private TextView ghStreak;
    private TextView ghCycles;
    private TextView ghUpdated;
    private TextView ghNotice;
    private Button ghStart;
    private Button ghStop;
    private LinearLayout ghActions;
    private ValueAnimator pulse;
    private HudView hud;
    private GaugeView gauge;
    private AuraView aura;
    private CandleChartView priceChart;
    private TextView ghChartTag;
    private TextView ghAiInsights;
    private TextView ghProfileScalp;
    private TextView ghProfileInst;
    private TextView ghProfileSwing;
    private LinearLayout ghFeed;
    private String ghProfile = "institutional";
    private JSONObject lastState;
    private Boolean lastRunning;
    private long lastSamples = -1L;
    private int lastSampleGain;
    private String transientPhase;
    private String transientSub;
    private int transientAccent;
    private long transientUntil;

    private String activeServer;
    private String activeToken;
    private String activeOwner;
    private String activeRepo;
    private String activePat;
    private String activeLogin;
    private String activePassword;
    private String activeMt5Server;

    private boolean githubVisible;
    private boolean polling;
    private boolean pollingBusy;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable poller = new Runnable() {
        @Override
        public void run() {
            if (!polling) {
                return;
            }
            refreshAll();
            ui.postDelayed(this, 3000);
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        Window window = getWindow();
        window.setStatusBarColor(BG);
        window.setNavigationBarColor(BG);
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);

        prefs = getSharedPreferences("flipper", MODE_PRIVATE);
        secure = new SecureStore(prefs);
        migrateSecrets();
        seedDefaults();

        // Locked build: when the PAT is baked in, GitHub mode is the only
        // route and there is no setup screen to walk through.
        if (hasGithubConfig()) {
            prefs.edit().putString("mode", MODE_GITHUB).apply();
        }
        mode = prefs.getString("mode", MODE_AGENT);
        ghProfile = prefs.getString("profile", "institutional");
        buildUi();

        if (MODE_GITHUB.equals(mode)) {
            if (hasGithubConfig()) {
                showGithub();
            } else {
                showSetup("");
            }
        } else if (hasAgentConfig()) {
            openPanel(
                    prefs.getString("server", ""),
                    secure.get("agent_token", "")
            );
        } else {
            showSetup("");
        }
    }

    private void migrateSecrets() {
        String legacy = prefs.getString("token", "");
        if (legacy != null && legacy.length() > 0) {
            if (secure.get("agent_token", "").length() == 0) {
                secure.put("agent_token", legacy);
            }
            prefs.edit().remove("token").apply();
        }
    }

    private void seedDefaults() {
        if (BuildDefaults.OWNER.length() == 0
                && BuildDefaults.REPO.length() == 0
                && BuildDefaults.PAT.length() == 0) {
            return;
        }
        SharedPreferences.Editor edit = prefs.edit();
        if (prefs.getString("owner", "").length() == 0
                && BuildDefaults.OWNER.length() > 0) {
            edit.putString("owner", BuildDefaults.OWNER);
        }
        if (prefs.getString("repo", "").length() == 0
                && BuildDefaults.REPO.length() > 0) {
            edit.putString("repo", BuildDefaults.REPO);
        }
        if (prefs.getString("mode", "").length() == 0
                && BuildDefaults.OWNER.length() > 0
                && BuildDefaults.REPO.length() > 0) {
            edit.putString("mode", MODE_GITHUB);
        }
        edit.apply();
        if (secure.get("gh_pat", "").length() == 0
                && BuildDefaults.PAT.length() > 0) {
            secure.put("gh_pat", BuildDefaults.PAT);
        }
    }

    private boolean hasAgentConfig() {
        return prefs.getString("server", "").length() > 0
                && secure.get("agent_token", "").length() > 0;
    }

    private boolean hasGithubConfig() {
        return prefs.getString("owner", "").length() > 0
                && prefs.getString("repo", "").length() > 0
                && secure.get("gh_pat", "").length() > 0;
    }

    // ------------------------------------------------------------------ ui
    private void buildUi() {
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(BG);
        setContentView(root);

        web = buildWeb();
        root.addView(web, full());

        setup = buildSetup();
        root.addView(setup, full());

        githubRoot = buildGithub();
        root.addView(githubRoot, full());
    }

    private WebView buildWeb() {
        WebView view = new WebView(this);
        view.setBackgroundColor(BG);
        view.setVisibility(View.GONE);
        WebSettings ws = view.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        ws.setCacheMode(WebSettings.LOAD_DEFAULT);
        ws.setLoadWithOverviewMode(true);
        ws.setUseWideViewPort(true);
        ws.setSupportZoom(false);
        ws.setBuiltInZoomControls(false);
        view.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest request) {
                return handleUrl(request.getUrl());
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView v, String url) {
                return handleUrl(Uri.parse(url));
            }

            @Override
            public void onPageFinished(WebView v, String url) {
                injectToken();
            }
        });
        view.setWebChromeClient(new WebChromeClient());
        view.addJavascriptInterface(new Bridge(), "Android");
        return view;
    }

    private ScrollView buildSetup() {
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(BG);

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER_HORIZONTAL);
        box.setPadding(dp(26), dp(48), dp(26), dp(32));
        scroll.addView(box, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));

        View hero = heroBanner(
                "ULTIMATE FLIPPER",
                "SMART FLIP  ·  GOLD  ·  LIVE DEMO");
        LinearLayout.LayoutParams heroLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(212));
        heroLp.bottomMargin = dp(16);
        box.addView(hero, heroLp);

        setupSub = new TextView(this);
        setupSub.setTextColor(MUTED);
        setupSub.setTextSize(14);
        setupSub.setGravity(Gravity.CENTER);
        setupSub.setLineSpacing(dp(2), 1f);
        LinearLayout.LayoutParams subLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        subLp.topMargin = dp(8);
        subLp.bottomMargin = dp(20);
        box.addView(setupSub, subLp);

        LinearLayout modes = new LinearLayout(this);
        modes.setOrientation(LinearLayout.HORIZONTAL);
        GradientDrawable modesBg = new GradientDrawable();
        modesBg.setColor(INPUT_BG);
        modesBg.setCornerRadius(dp(12));
        modesBg.setStroke(dp(1), LINE);
        modes.setBackground(modesBg);
        modes.setPadding(dp(4), dp(4), dp(4), dp(4));
        LinearLayout.LayoutParams modesLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        modesLp.bottomMargin = dp(6);
        box.addView(modes, modesLp);

        modeAgent = modeButton("AGENT");
        modeGithub = modeButton("GITHUB");
        modes.addView(modeAgent, weight());
        modes.addView(modeGithub, weight());
        modeAgent.setOnClickListener(v -> setMode(MODE_AGENT));
        modeGithub.setOnClickListener(v -> setMode(MODE_GITHUB));
        if (hasGithubConfig()) {
            // Locked build: no mode switch, no setup route.
            modes.setVisibility(View.GONE);
        }

        agentBox = new LinearLayout(this);
        agentBox.setOrientation(LinearLayout.VERTICAL);
        box.addView(agentBox, matchWrap());
        addField(agentBox, "AGENT URL",
                serverInput = input("http://192.168.1.10:8080",
                        InputType.TYPE_TEXT_VARIATION_URI));
        addField(agentBox, "PAIRING TOKEN",
                tokenInput = input("token printed by the agent",
                        InputType.TYPE_CLASS_TEXT));

        githubBox = new LinearLayout(this);
        githubBox.setOrientation(LinearLayout.VERTICAL);
        box.addView(githubBox, matchWrap());
        addField(githubBox, "GITHUB OWNER",
                ownerInput = input("pu22795-commits",
                        InputType.TYPE_CLASS_TEXT));
        addField(githubBox, "REPOSITORY",
                repoInput = input("ultimate-flipper-bot",
                        InputType.TYPE_CLASS_TEXT));
        addField(githubBox, "FINE-GRAINED PAT",
                patInput = input("repo + actions: read/write",
                        InputType.TYPE_CLASS_TEXT
                                | InputType.TYPE_TEXT_VARIATION_PASSWORD));
        addField(githubBox, "MT5 LOGIN  (OPTIONAL)",
                loginInput = input("blank = repository secret",
                        InputType.TYPE_CLASS_NUMBER));
        addField(githubBox, "MT5 PASSWORD  (OPTIONAL)",
                passwordInput = input("blank = repository secret",
                        InputType.TYPE_CLASS_TEXT
                                | InputType.TYPE_TEXT_VARIATION_PASSWORD));
        addField(githubBox, "MT5 SERVER  (OPTIONAL)",
                mt5ServerInput = input("blank = repository secret",
                        InputType.TYPE_CLASS_TEXT));

        connectButton = new Button(this);
        connectButton.setAllCaps(true);
        connectButton.setTextColor(Color.rgb(4, 18, 10));
        connectButton.setTextSize(13);
        connectButton.setTypeface(null, Typeface.BOLD);
        connectButton.setLetterSpacing(0.08f);
        GradientDrawable btnBg = new GradientDrawable();
        btnBg.setShape(GradientDrawable.RECTANGLE);
        btnBg.setCornerRadius(dp(13));
        btnBg.setOrientation(GradientDrawable.Orientation.LEFT_RIGHT);
        btnBg.setColors(new int[]{GREEN, CYAN, VIOLET});
        connectButton.setBackground(btnBg);
        LinearLayout.LayoutParams btnLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(52));
        btnLp.topMargin = dp(20);
        box.addView(connectButton, btnLp);
        connectButton.setOnClickListener(v -> connect());

        progress = new ProgressBar(this);
        progress.setIndeterminateTintList(ColorStateList.valueOf(CYAN));
        progress.setVisibility(View.GONE);
        LinearLayout.LayoutParams progressLp = new LinearLayout.LayoutParams(dp(28), dp(28));
        progressLp.topMargin = dp(12);
        progressLp.gravity = Gravity.CENTER_HORIZONTAL;
        box.addView(progress, progressLp);

        errorView = new TextView(this);
        errorView.setTextColor(RED);
        errorView.setTextSize(13);
        errorView.setGravity(Gravity.CENTER);
        errorView.setLineSpacing(dp(2), 1f);
        LinearLayout.LayoutParams errLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        errLp.topMargin = dp(12);
        box.addView(errorView, errLp);

        TextView hint = new TextView(this);
        hint.setText(
                "AGENT: the phone talks to the control agent on the MT5 host.\n\n"
                        + "GITHUB: the phone dispatches mt5_bot.yml, cancels the active "
                        + "run, and reads state.json. The PAT is encrypted with the "
                        + "Android Keystore. Leave the MT5 fields blank to use the "
                        + "repository secrets; filled fields override them for one "
                        + "dispatch and are visible in GitHub run metadata."
        );
        hint.setTextColor(MUTED);
        hint.setTextSize(12);
        hint.setLineSpacing(dp(3), 1f);
        hint.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams hintLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        hintLp.topMargin = dp(26);
        box.addView(hint, hintLp);

        return scroll;
    }

    private View buildGithub() {
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(BG);
        root.setVisibility(View.GONE);

        // Full-bleed robot: the picture is the screen, not a banner.
        ImageView backdrop = new ImageView(this);
        backdrop.setImageResource(R.drawable.trading_robo);
        backdrop.setScaleType(ImageView.ScaleType.CENTER_CROP);
        root.addView(backdrop, full());
        ValueAnimator zoom = ValueAnimator.ofFloat(1.05f, 1.15f);
        zoom.setDuration(14000);
        zoom.setRepeatCount(ValueAnimator.INFINITE);
        zoom.setRepeatMode(ValueAnimator.REVERSE);
        zoom.setInterpolator(new LinearInterpolator());
        zoom.addUpdateListener(animation -> {
            float scale = (float) animation.getAnimatedValue();
            backdrop.setScaleX(scale);
            backdrop.setScaleY(scale);
        });
        zoom.start();

        View scrim = new View(this);
        GradientDrawable scrimBg = new GradientDrawable(
                GradientDrawable.Orientation.BOTTOM_TOP,
                new int[]{0xF2070A0F, 0xB8070A0F, 0x44070A0F});
        scrim.setBackground(scrimBg);
        root.addView(scrim, full());

        aura = new AuraView(this);
        root.addView(aura, full());
        aura.start();

        hud = new HudView(this);
        root.addView(hud, full());
        hud.start();

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(Color.TRANSPARENT);
        scroll.setVerticalScrollBarEnabled(false);
        root.addView(scroll, full());

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(34), dp(20), dp(34));
        scroll.addView(box, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView kicker = new TextView(this);
        kicker.setText("ULTIMATE FLIPPER");
        kicker.setTextColor(TXT);
        kicker.setTextSize(24);
        kicker.setTypeface(null, Typeface.BOLD);
        kicker.setLetterSpacing(0.14f);
        kicker.setGravity(Gravity.CENTER);
        kicker.setShadowLayer(dp(12), 0, 0, CYAN);
        box.addView(kicker);

        TextView sub = new TextView(this);
        sub.setText("SMART FLIP  ·  GOLD  ·  LIVE DEMO");
        sub.setTextColor(0xFFD7E2EE);
        sub.setTextSize(10);
        sub.setTypeface(null, Typeface.BOLD);
        sub.setLetterSpacing(0.18f);
        sub.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams subLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        subLp.topMargin = dp(6);
        box.addView(sub, subLp);

        ghStatus = new TextView(this);
        ghStatus.setText("IDLE");
        ghStatus.setTextSize(11);
        ghStatus.setTypeface(null, Typeface.BOLD);
        ghStatus.setLetterSpacing(0.10f);
        ghStatus.setGravity(Gravity.CENTER);
        stylePill(ghStatus, MUTED);
        LinearLayout.LayoutParams statusLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(34));
        statusLp.gravity = Gravity.CENTER_HORIZONTAL;
        statusLp.topMargin = dp(14);
        box.addView(ghStatus, statusLp);

        processCard = glassCard();
        processCard.setPadding(dp(18), dp(16), dp(18), dp(14));
        LinearLayout.LayoutParams processLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        processLp.topMargin = dp(14);
        box.addView(processCard, processLp);

        // Live price cockpit: the published M1 series plus the entry,
        // broker stop and any working orders drawn straight onto the bars.
        LinearLayout chartCard = glassCard();
        chartCard.setPadding(dp(14), dp(12), dp(14), dp(10));
        LinearLayout chartHead = new LinearLayout(this);
        chartHead.setOrientation(LinearLayout.HORIZONTAL);
        chartHead.setGravity(Gravity.CENTER_VERTICAL);
        TextView chartLabel = label("LIVE CHART");
        chartLabel.setTextSize(10);
        chartLabel.setLetterSpacing(0.22f);
        chartHead.addView(chartLabel, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        ghChartTag = value("M1 · —", 10);
        ghChartTag.setTextColor(MUTED);
        chartHead.addView(ghChartTag);
        chartCard.addView(chartHead);
        priceChart = new CandleChartView(this);
        LinearLayout.LayoutParams chartLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(230));
        chartLp.topMargin = dp(8);
        chartCard.addView(priceChart, chartLp);
        LinearLayout.LayoutParams chartCardLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        chartCardLp.topMargin = dp(12);
        box.addView(chartCard, chartCardLp);

        processAccent = new View(this);
        GradientDrawable processBar = new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT,
                new int[]{CYAN, VIOLET, PINK});
        processBar.setCornerRadius(dp(2));
        processAccent.setBackground(processBar);
        LinearLayout.LayoutParams accentLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(3));
        accentLp.bottomMargin = dp(12);
        processCard.addView(processAccent, accentLp);

        LinearLayout processHead = new LinearLayout(this);
        processHead.setOrientation(LinearLayout.HORIZONTAL);
        processHead.setGravity(Gravity.CENTER_VERTICAL);
        TextView processLabel = label("PROCESS");
        processLabel.setTextSize(10);
        processLabel.setLetterSpacing(0.22f);
        processHead.addView(processLabel, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView processLive = label("LIVE");
        processLive.setTextSize(9);
        processLive.setLetterSpacing(0.18f);
        processLive.setTextColor(CYAN);
        processHead.addView(processLive);
        processCard.addView(processHead);

        ghProcess = value("SLEEPING", 27);
        ghProcess.setLetterSpacing(0.08f);
        ghProcess.setTextColor(MUTED);
        LinearLayout.LayoutParams phaseLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        phaseLp.topMargin = dp(6);
        processCard.addView(ghProcess, phaseLp);

        ghProcessSub = new TextView(this);
        ghProcessSub.setText("No active run — the bot is flat.");
        ghProcessSub.setTextColor(0xFFD7E2EE);
        ghProcessSub.setTextSize(12);
        ghProcessSub.setLineSpacing(dp(2), 1f);
        LinearLayout.LayoutParams processSubLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        processSubLp.topMargin = dp(4);
        processCard.addView(ghProcessSub, processSubLp);

        processPulse = new PulseLine(this);
        LinearLayout.LayoutParams pulseLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(34));
        pulseLp.topMargin = dp(8);
        processCard.addView(processPulse, pulseLp);
        processPulse.start();

        ghProcessReason = new TextView(this);
        ghProcessReason.setTextColor(MUTED);
        ghProcessReason.setTextSize(10);
        ghProcessReason.setTypeface(Typeface.MONOSPACE);
        ghProcessReason.setLetterSpacing(0.03f);
        ghProcessReason.setLineSpacing(dp(2), 1f);
        LinearLayout.LayoutParams reasonLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        reasonLp.topMargin = dp(6);
        processCard.addView(ghProcessReason, reasonLp);

        ghProcessChips = new TextView(this);
        ghProcessChips.setTextColor(CYAN);
        ghProcessChips.setTextSize(10);
        ghProcessChips.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        ghProcessChips.setLetterSpacing(0.02f);
        ghProcessChips.setLineSpacing(dp(3), 1f);
        LinearLayout.LayoutParams chipsLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        chipsLp.topMargin = dp(6);
        processCard.addView(ghProcessChips, chipsLp);

        // Animated radial gauge with the AI probability inside it.
        FrameLayout gaugeWrap = new FrameLayout(this);
        LinearLayout.LayoutParams gaugeLp = new LinearLayout.LayoutParams(
                dp(236), dp(236));
        gaugeLp.gravity = Gravity.CENTER_HORIZONTAL;
        gaugeLp.topMargin = dp(4);
        gauge = new GaugeView(this);
        gaugeWrap.addView(gauge, full());
        LinearLayout gaugeText = new LinearLayout(this);
        gaugeText.setOrientation(LinearLayout.VERTICAL);
        gaugeText.setGravity(Gravity.CENTER);
        ghAi = value("—", 36);
        ghAi.setGravity(Gravity.CENTER);
        ghAi.setShadowLayer(dp(16), 0, 0, CYAN);
        TextView aiLabel = label("AI P(UP)");
        aiLabel.setGravity(Gravity.CENTER);
        aiLabel.setTextSize(10);
        ghRegime = value("—", 13);
        ghRegime.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams regimeLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        regimeLp.topMargin = dp(4);
        gaugeText.addView(ghAi);
        gaugeText.addView(aiLabel);
        gaugeText.addView(ghRegime, regimeLp);
        gaugeWrap.addView(gaugeText, full());
        box.addView(gaugeWrap, gaugeLp);
        gauge.start();

        // The gauge shows conviction; this strip shows what feeds it.
        ghAiInsights = new TextView(this);
        ghAiInsights.setText("OFI —  ·  ATR —  ·  —");
        ghAiInsights.setTextColor(0xFFD7E2EE);
        ghAiInsights.setTextSize(10);
        ghAiInsights.setTypeface(Typeface.MONOSPACE);
        ghAiInsights.setGravity(Gravity.CENTER);
        ghAiInsights.setLineSpacing(dp(2), 1f);
        LinearLayout.LayoutParams insightLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        insightLp.topMargin = dp(2);
        box.addView(ghAiInsights, insightLp);

        LinearLayout equityCard = glassCard();
        equityCard.addView(label("ACCOUNT"));
        ghEquity = value("Equity —\nBalance —", 20);
        LinearLayout.LayoutParams eqLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        eqLp.topMargin = dp(8);
        equityCard.addView(ghEquity, eqLp);
        LinearLayout.LayoutParams cardLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        cardLp.topMargin = dp(6);
        box.addView(equityCard, cardLp);

        // Desk tape: the last closed trades and the orders behind them.
        LinearLayout feedCard = glassCard();
        feedCard.setPadding(dp(16), dp(14), dp(16), dp(10));
        feedCard.addView(label("ACTIVITY"));
        ghFeed = new LinearLayout(this);
        ghFeed.setOrientation(LinearLayout.VERTICAL);
        ScrollView feedScroll = new ScrollView(this);
        feedScroll.setVerticalScrollBarEnabled(true);
        feedScroll.addView(ghFeed, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));
        LinearLayout.LayoutParams feedLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(188));
        feedLp.topMargin = dp(8);
        feedCard.addView(feedScroll, feedLp);
        LinearLayout.LayoutParams feedCardLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        feedCardLp.topMargin = dp(12);
        box.addView(feedCard, feedCardLp);

        LinearLayout rowGrowth = statRow();
        ghWinRate = statGlass(rowGrowth, "WIN RATE", GREEN);
        ghMult = statGlass(rowGrowth, "RISK MULT", CYAN);
        box.addView(rowGrowth, rowLp());

        LinearLayout rowStreak = statRow();
        ghStreak = statGlass(rowStreak, "STREAK", VIOLET);
        ghCycles = statGlass(rowStreak, "CYCLES", AMBER);
        box.addView(rowStreak, rowLp());

        LinearLayout rowBasket = statRow();
        ghAvg = statGlass(rowBasket, "BASKET AVG", BLUE);
        ghVolume = statGlass(rowBasket, "TOTAL VOLUME", AMBER);
        box.addView(rowBasket, rowLp());

        LinearLayout rowRisk = statRow();
        ghDrawdown = statGlass(rowRisk, "DAILY DRAWDOWN", GREEN);
        ghPending = statGlass(rowRisk, "PENDING", PINK);
        box.addView(rowRisk, rowLp());

        ghUpdated = new TextView(this);
        ghUpdated.setText("updated —");
        ghUpdated.setTextColor(MUTED);
        ghUpdated.setTextSize(11);
        ghUpdated.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams updatedLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        updatedLp.topMargin = dp(16);
        box.addView(ghUpdated, updatedLp);

        ghNotice = new TextView(this);
        ghNotice.setTextColor(MUTED);
        ghNotice.setTextSize(12);
        ghNotice.setGravity(Gravity.CENTER);
        ghNotice.setLineSpacing(dp(2), 1f);
        LinearLayout.LayoutParams noticeLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        noticeLp.topMargin = dp(12);
        box.addView(ghNotice, noticeLp);

        box.addView(label("PROFILE"));
        LinearLayout profiles = new LinearLayout(this);
        profiles.setOrientation(LinearLayout.HORIZONTAL);
        GradientDrawable profilesBg = new GradientDrawable();
        profilesBg.setColor(INPUT_BG);
        profilesBg.setCornerRadius(dp(12));
        profilesBg.setStroke(dp(1), LINE);
        profiles.setBackground(profilesBg);
        profiles.setPadding(dp(4), dp(4), dp(4), dp(4));
        LinearLayout.LayoutParams profilesLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        profilesLp.topMargin = dp(8);
        box.addView(profiles, profilesLp);

        ghProfileScalp = modeButton("SCALP");
        ghProfileInst = modeButton("INST");
        ghProfileSwing = modeButton("SWING");
        profiles.addView(ghProfileScalp, weight());
        profiles.addView(ghProfileInst, weight());
        profiles.addView(ghProfileSwing, weight());
        ghProfileScalp.setOnClickListener(v -> setGithubProfile("scalp"));
        ghProfileInst.setOnClickListener(v -> setGithubProfile("institutional"));
        ghProfileSwing.setOnClickListener(v -> setGithubProfile("swing"));
        styleGithubProfile();

        ghActions = new LinearLayout(this);
        ghActions.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams actionsLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(56));
        actionsLp.topMargin = dp(20);
        box.addView(ghActions, actionsLp);

        ghStart = gradientButton("START", GREEN, CYAN, Color.rgb(4, 18, 10), 13);
        ghStop = gradientButton("STOP", RED, ORANGE, Color.WHITE, 13);
        ghStart.setOnClickListener(v -> startBot());
        ghStop.setOnClickListener(v -> stopBot());
        LinearLayout.LayoutParams startLp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
        startLp.rightMargin = dp(6);
        LinearLayout.LayoutParams stopLp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
        stopLp.leftMargin = dp(6);
        ghActions.addView(ghStart, startLp);
        ghActions.addView(ghStop, stopLp);

        LinearLayout secondary = new LinearLayout(this);
        secondary.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams secondaryLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(46));
        secondaryLp.topMargin = dp(10);
        box.addView(secondary, secondaryLp);

        Button refresh = gradientButton("REFRESH", BLUE, CYAN, Color.WHITE, 11);
        Button settings = gradientButton("SETTINGS", VIOLET, PINK, Color.WHITE, 11);
        refresh.setOnClickListener(v -> refreshAll());
        settings.setOnClickListener(v -> showSetup(""));
        // Locked build: no credential or setup screen.
        settings.setVisibility(View.GONE);
        LinearLayout.LayoutParams refreshLp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
        LinearLayout.LayoutParams settingsLp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
        secondary.addView(refresh, refreshLp);
        secondary.addView(settings, settingsLp);

        TextView hint = new TextView(this);
        hint.setText(
                "START dispatches mt5_bot.yml with the selected profile. "
                        + "SWING runs all eight symbols through the quant gate. "
                        + "STOP cancels the active run. State refreshes every 3s."
        );
        hint.setTextColor(MUTED);
        hint.setTextSize(11);
        hint.setLineSpacing(dp(2), 1f);
        hint.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams hintLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        hintLp.topMargin = dp(22);
        box.addView(hint, hintLp);

        return root;
    }

    private LinearLayout card() {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(INPUT_BG);
        bg.setCornerRadius(dp(16));
        bg.setStroke(dp(1), LINE);
        card.setBackground(bg);
        card.setPadding(dp(16), dp(14), dp(16), dp(14));
        return card;
    }

    private LinearLayout statRow() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        return row;
    }

    private LinearLayout.LayoutParams rowLp() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(10);
        return lp;
    }

    private TextView stat(LinearLayout row, String heading, int color) {
        LinearLayout card = card();
        TextView label = label(heading);
        card.addView(label);
        TextView value = value("—", 18);
        value.setTextColor(color);
        LinearLayout.LayoutParams valueLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        valueLp.topMargin = dp(6);
        card.addView(value, valueLp);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lp.rightMargin = dp(5);
        lp.leftMargin = dp(5);
        row.addView(card, lp);
        return value;
    }

    private LinearLayout glassCard() {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(0xB30A1017);
        bg.setCornerRadius(dp(18));
        bg.setStroke(dp(1), 0x33FFFFFF);
        card.setBackground(bg);
        card.setPadding(dp(16), dp(14), dp(16), dp(14));
        card.setElevation(dp(6));
        return card;
    }

    private TextView statGlass(LinearLayout row, String heading, int color) {
        LinearLayout card = glassCard();
        TextView headingView = label(heading);
        card.addView(headingView);
        TextView valueView = value("—", 18);
        valueView.setTextColor(color);
        LinearLayout.LayoutParams valueLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        valueLp.topMargin = dp(6);
        card.addView(valueView, valueLp);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lp.rightMargin = dp(5);
        lp.leftMargin = dp(5);
        row.addView(card, lp);
        return valueView;
    }

    private TextView label(String text) {
        TextView v = new TextView(this);
        v.setText(text);
        v.setTextColor(MUTED);
        v.setTextSize(9);
        v.setTypeface(null, Typeface.BOLD);
        v.setLetterSpacing(0.16f);
        return v;
    }

    private TextView value(String text, int size) {
        TextView v = new TextView(this);
        v.setText(text);
        v.setTextColor(TXT);
        v.setTextSize(size);
        v.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        v.setLineSpacing(dp(2), 1f);
        return v;
    }

    private TextView modeButton(String text) {
        TextView v = new TextView(this);
        v.setText(text);
        v.setTextSize(11);
        v.setTypeface(null, Typeface.BOLD);
        v.setLetterSpacing(0.10f);
        v.setGravity(Gravity.CENTER);
        v.setPadding(dp(8), dp(11), dp(8), dp(11));
        return v;
    }

    private void styleMode(TextView view, boolean selected) {
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(9));
        if (selected) {
            bg.setOrientation(GradientDrawable.Orientation.LEFT_RIGHT);
            bg.setColors(new int[]{GREEN, CYAN});
            view.setTextColor(Color.rgb(4, 18, 10));
        } else {
            bg.setColor(Color.TRANSPARENT);
            view.setTextColor(MUTED);
        }
        view.setBackground(bg);
    }

    private void setGithubProfile(String next) {
        String value = next == null ? "" : next.trim().toLowerCase(Locale.US);
        if (!"scalp".equals(value)
                && !"institutional".equals(value)
                && !"swing".equals(value)) {
            value = "institutional";
        }
        ghProfile = value;
        prefs.edit().putString("profile", ghProfile).apply();
        styleGithubProfile();
    }

    private void styleGithubProfile() {
        if (ghProfileScalp == null) {
            return;
        }
        styleMode(ghProfileScalp, "scalp".equals(ghProfile));
        styleMode(ghProfileInst, "institutional".equals(ghProfile));
        styleMode(ghProfileSwing, "swing".equals(ghProfile));
    }

    private void addField(LinearLayout parent, String labelText, EditText field) {
        parent.addView(label(labelText));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(6);
        parent.addView(field, lp);
    }

    private EditText input(String hint, int inputType) {
        EditText e = new EditText(this);
        e.setHint(hint);
        e.setHintTextColor(MUTED);
        e.setTextColor(TXT);
        e.setTextSize(15);
        e.setInputType(inputType);
        e.setSingleLine(true);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(INPUT_BG);
        bg.setCornerRadius(dp(12));
        bg.setStroke(dp(1), LINE);
        e.setBackground(bg);
        e.setPadding(dp(14), dp(13), dp(14), dp(13));
        return e;
    }

    private View heroBanner(String titleText, String subText) {
        FrameLayout hero = new FrameLayout(this);
        ImageView img = new ImageView(this);
        img.setImageResource(R.drawable.trading_robo);
        img.setScaleType(ImageView.ScaleType.CENTER_CROP);
        hero.addView(img, full());

        View scrim = new View(this);
        GradientDrawable scrimBg = new GradientDrawable(
                GradientDrawable.Orientation.BOTTOM_TOP,
                new int[]{0xF2070A0F, 0x55070A0F});
        scrim.setBackground(scrimBg);
        hero.addView(scrim, full());

        LinearLayout overlay = new LinearLayout(this);
        overlay.setOrientation(LinearLayout.VERTICAL);
        overlay.setGravity(Gravity.CENTER_HORIZONTAL | Gravity.BOTTOM);
        overlay.setPadding(dp(18), dp(18), dp(18), dp(16));

        TextView title = new TextView(this);
        title.setText(titleText);
        title.setTextColor(TXT);
        title.setTextSize(22);
        title.setTypeface(null, Typeface.BOLD);
        title.setLetterSpacing(0.12f);
        title.setGravity(Gravity.CENTER);
        overlay.addView(title);

        View accent = accentBar();
        LinearLayout.LayoutParams accentLp = new LinearLayout.LayoutParams(dp(132), dp(4));
        accentLp.gravity = Gravity.CENTER_HORIZONTAL;
        accentLp.topMargin = dp(8);
        overlay.addView(accent, accentLp);

        TextView sub = new TextView(this);
        sub.setText(subText);
        sub.setTextColor(0xFFD7E2EE);
        sub.setTextSize(11);
        sub.setTypeface(null, Typeface.BOLD);
        sub.setLetterSpacing(0.14f);
        sub.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams subLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        subLp.topMargin = dp(8);
        overlay.addView(sub, subLp);

        hero.addView(overlay, full());

        GradientDrawable mask = new GradientDrawable();
        mask.setCornerRadius(dp(18));
        mask.setColor(0xFFFFFFFF);
        hero.setBackground(mask);
        hero.setClipToOutline(true);
        hero.setElevation(dp(8));
        return hero;
    }

    private View accentBar() {
        View bar = new View(this);
        GradientDrawable bg = new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT,
                new int[]{GREEN, CYAN, VIOLET, PINK});
        bg.setCornerRadius(dp(3));
        bar.setBackground(bg);
        return bar;
    }

    private Button gradientButton(
            String text, int start, int end, int fgColor, int size
    ) {
        Button b = actionButton(text, start, fgColor);
        b.setTextSize(size);
        GradientDrawable bg = new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT,
                new int[]{start, end});
        bg.setCornerRadius(dp(13));
        b.setBackground(bg);
        return b;
    }

    private Button actionButton(String text, int bgColor, int fgColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(true);
        b.setTextColor(fgColor);
        b.setTextSize(13);
        b.setTypeface(null, Typeface.BOLD);
        b.setLetterSpacing(0.10f);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(13));
        bg.setColor(bgColor);
        b.setBackground(bg);
        return b;
    }

    private Button outlineButton(String text) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(true);
        b.setTextColor(TXT);
        b.setTextSize(11);
        b.setTypeface(null, Typeface.BOLD);
        b.setLetterSpacing(0.10f);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(12));
        bg.setColor(INPUT_BG);
        bg.setStroke(dp(1), LINE);
        b.setBackground(bg);
        return b;
    }

    private void stylePill(TextView view, int color) {
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(17));
        bg.setColor(Color.argb(26, Color.red(color), Color.green(color), Color.blue(color)));
        bg.setStroke(dp(1), Color.argb(110, Color.red(color), Color.green(color), Color.blue(color)));
        view.setBackground(bg);
        view.setTextColor(color);
        view.setPadding(dp(18), 0, dp(18), 0);
    }

    private void setMode(String next) {
        if (hasGithubConfig()) {
            mode = MODE_GITHUB;
        } else {
            mode = MODE_GITHUB.equals(next) ? MODE_GITHUB : MODE_AGENT;
        }
        prefs.edit().putString("mode", mode).apply();
        applyModeUi();
        errorView.setText("");
    }

    private void applyModeUi() {
        boolean github = MODE_GITHUB.equals(mode);
        agentBox.setVisibility(github ? View.GONE : View.VISIBLE);
        githubBox.setVisibility(github ? View.VISIBLE : View.GONE);
        styleMode(modeAgent, !github);
        styleMode(modeGithub, github);
        connectButton.setText(github ? "CONNECT GITHUB" : "CONNECT AGENT");
        setupSub.setText(
                github
                        ? "Dispatch and control the MT5 bot from GitHub Actions."
                        : "Connect to the agent running on your MT5 host."
        );
    }

    private void showSetup(String error) {
        if (hasGithubConfig()) {
            showGithub();
            return;
        }
        githubVisible = false;
        stopPolling();
        activeServer = null;
        activeToken = null;
        setup.setVisibility(View.VISIBLE);
        web.setVisibility(View.GONE);
        githubRoot.setVisibility(View.GONE);
        web.loadUrl("about:blank");
        errorView.setText(error == null ? "" : error);
        connectButton.setEnabled(true);
        progress.setVisibility(View.GONE);

        serverInput.setText(prefs.getString("server", ""));
        tokenInput.setText(secure.get("agent_token", ""));
        ownerInput.setText(prefs.getString("owner", ""));
        repoInput.setText(prefs.getString("repo", ""));
        patInput.setText(secure.get("gh_pat", ""));
        loginInput.setText(prefs.getString("login", ""));
        passwordInput.setText(secure.get("mt5_password", ""));
        mt5ServerInput.setText(prefs.getString("mt5_server", ""));
        applyModeUi();
    }

    private void openPanel(String server, String token) {
        activeServer = server;
        activeToken = token;
        setup.setVisibility(View.GONE);
        githubRoot.setVisibility(View.GONE);
        web.setVisibility(View.VISIBLE);
        web.loadUrl(server + "/m#token=" + Uri.encode(token));
    }

    @SuppressLint("JavascriptInterface")
    private void injectToken() {
        if (activeToken == null) {
            return;
        }
        String js = "try{localStorage.setItem('flipper_token',"
                + JSONObject.quote(activeToken) + ");}catch(e){}";
        web.evaluateJavascript(js, null);
    }

    private boolean handleUrl(Uri uri) {
        if (uri == null) {
            return false;
        }
        String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase();
        if (scheme.equals("http") || scheme.equals("https")) {
            String host = uri.getHost();
            String panelHost = null;
            try {
                panelHost = Uri.parse(activeServer).getHost();
            } catch (Exception ignored) {
            }
            if (host != null && panelHost != null && host.equalsIgnoreCase(panelHost)) {
                return false;
            }
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, uri));
            } catch (Exception ignored) {
            }
            return true;
        }
        if (scheme.equals("whatsapp") || scheme.equals("tg")
                || scheme.equals("mailto") || scheme.equals("tel")) {
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, uri));
            } catch (Exception ignored) {
            }
            return true;
        }
        return false;
    }

    // ------------------------------------------------------------- connect
    private void connect() {
        if (MODE_GITHUB.equals(mode)) {
            connectGithub();
        } else {
            connectAgent();
        }
    }

    private void connectAgent() {
        String raw = serverInput.getText().toString().trim();
        String token = tokenInput.getText().toString().trim();
        if (raw.length() == 0) {
            errorView.setText("Agent URL is required.");
            return;
        }
        if (token.length() == 0) {
            errorView.setText("Pairing token is required.");
            return;
        }
        final String server = normalize(raw);
        errorView.setText("");
        setConnecting(true, "CONNECTING");

        new Thread(() -> {
            String error = null;
            try {
                int code = probe(server, token);
                if (code == 200) {
                    prefs.edit()
                            .putString("server", server)
                            .putString("mode", MODE_AGENT)
                            .apply();
                    secure.put("agent_token", token);
                    ui.post(() -> {
                        progress.setVisibility(View.GONE);
                        openPanel(server, token);
                    });
                    return;
                }
                if (code == 401) {
                    error = "Token rejected by the agent.";
                } else {
                    error = "Agent returned HTTP " + code + ".";
                }
            } catch (Exception exc) {
                String msg = exc.getMessage();
                error = "Cannot reach agent" + (msg == null ? "." : (": " + msg));
            }
            final String finalError = error;
            ui.post(() -> {
                progress.setVisibility(View.GONE);
                setConnecting(false, "CONNECT AGENT");
                errorView.setText(finalError);
            });
        }).start();
    }

    private void connectGithub() {
        String owner = ownerInput.getText().toString().trim();
        String repo = repoInput.getText().toString().trim();
        String pat = patInput.getText().toString().trim();
        String login = loginInput.getText().toString().trim();
        String password = passwordInput.getText().toString();
        String server = mt5ServerInput.getText().toString().trim();
        if (owner.length() == 0 || repo.length() == 0) {
            errorView.setText("GitHub owner and repository are required.");
            return;
        }
        if (pat.length() == 0) {
            errorView.setText("GitHub PAT is required.");
            return;
        }
        boolean anyCredential = login.length() > 0
                || password.length() > 0 || server.length() > 0;
        boolean allCredentials = login.length() > 0
                && password.length() > 0 && server.length() > 0;
        if (anyCredential && !allCredentials) {
            errorView.setText(
                    "Fill all three MT5 fields, or leave all three blank "
                            + "to use repository secrets."
            );
            return;
        }
        errorView.setText("");
        setConnecting(true, "CHECKING");

        new Thread(() -> {
            String error = null;
            try {
                HttpResult result = request(
                        "GET",
                        "https://api.github.com/repos/" + owner + "/" + repo,
                        pat,
                        null
                );
                if (result.code == 200) {
                    boolean secretOk = secure.put("gh_pat", pat);
                    if (secretOk && allCredentials) {
                        secretOk = secure.put("mt5_password", password);
                    }
                    if (!secretOk) {
                        error = "Android Keystore could not encrypt the secrets.";
                    } else {
                        SharedPreferences.Editor edit = prefs.edit()
                                .putString("owner", owner)
                                .putString("repo", repo)
                                .putString("mode", MODE_GITHUB);
                        if (allCredentials) {
                            edit.putString("login", login)
                                    .putString("mt5_server", server);
                        } else {
                            edit.remove("login").remove("mt5_server");
                            secure.remove("mt5_password");
                        }
                        edit.apply();
                        ui.post(() -> {
                            progress.setVisibility(View.GONE);
                            showGithub();
                        });
                        return;
                    }
                } else if (result.code == 401) {
                    error = "GitHub PAT rejected.";
                } else if (result.code == 403) {
                    error = "PAT lacks access to this repository.";
                } else if (result.code == 404) {
                    error = "Repository not found for this PAT.";
                } else {
                    error = "GitHub returned HTTP " + result.code + ".";
                }
            } catch (Exception exc) {
                error = "Cannot reach GitHub" + (exc.getMessage() == null
                        ? "." : (": " + exc.getMessage()));
            }
            final String finalError = error;
            ui.post(() -> {
                progress.setVisibility(View.GONE);
                setConnecting(false, "CONNECT GITHUB");
                errorView.setText(finalError);
            });
        }).start();
    }

    private void setConnecting(boolean busy, String text) {
        connectButton.setEnabled(!busy);
        connectButton.setText(text);
        progress.setVisibility(busy ? View.VISIBLE : View.GONE);
    }

    private int probe(String server, String token) throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(server + "/api/status").openConnection();
        conn.setConnectTimeout(10000);
        conn.setReadTimeout(10000);
        conn.setRequestMethod("GET");
        conn.setRequestProperty("Authorization", "Bearer " + token);
        conn.setRequestProperty("Accept", "application/json");
        int code = conn.getResponseCode();
        conn.disconnect();
        return code;
    }

    private String normalize(String raw) {
        String s = raw.trim();
        if (!s.startsWith("http://") && !s.startsWith("https://")) {
            s = "http://" + s;
        }
        while (s.endsWith("/")) {
            s = s.substring(0, s.length() - 1);
        }
        return s;
    }

    private String repoBase() {
        return "https://api.github.com/repos/" + activeOwner + "/" + activeRepo;
    }

    private String stateUrl() {
        return "https://raw.githubusercontent.com/" + activeOwner + "/"
                + activeRepo + "/main/state.json?t=" + System.currentTimeMillis();
    }

    private String contentsUrl() {
        return repoBase() + "/contents/state.json?ref=main&t="
                + System.currentTimeMillis();
    }

    private JSONObject fetchState(String pat) throws Exception {
        // The Contents API is never CDN-cached, so balance and equity are
        // always the numbers the bot last published.
        HttpResult api = request("GET", contentsUrl(), pat, null);
        if (api.code == 200) {
            JSONObject payload = new JSONObject(api.body);
            String encoded = payload.optString("content", "");
            if (encoded.length() > 0) {
                byte[] raw = Base64.decode(
                        encoded.replaceAll("\\s", ""), Base64.DEFAULT);
                return new JSONObject(
                        new String(raw, StandardCharsets.UTF_8));
            }
        }
        HttpResult fallback = request("GET", stateUrl(), null, null);
        if (fallback.code == 200) {
            return new JSONObject(fallback.body);
        }
        throw new Exception("state.json HTTP "
                + (api.code != 200 ? api.code : fallback.code));
    }

    private String runsUrl() {
        return repoBase() + OWNER_REPO + "?status=in_progress&per_page=20";
    }

    private void showGithub() {
        String owner = prefs.getString("owner", "");
        String repo = prefs.getString("repo", "");
        String pat = secure.get("gh_pat", "");
        activeOwner = owner;
        activeRepo = repo;
        activePat = pat;
        activeLogin = prefs.getString("login", "");
        activePassword = secure.get("mt5_password", "");
        activeMt5Server = prefs.getString("mt5_server", "");
        if (owner.length() == 0 || repo.length() == 0 || pat.length() == 0) {
            showSetup("GitHub settings are incomplete.");
            return;
        }
        setup.setVisibility(View.GONE);
        web.setVisibility(View.GONE);
        githubRoot.setVisibility(View.VISIBLE);
        githubVisible = true;
        ghNotice.setText("");
        setStatus("CHECKING", MUTED);
        setTransient(
                "WAKING",
                "Reading the repo and the last state.",
                AMBER,
                6000L
        );
        renderProcess();
        startPolling();
    }

    // ------------------------------------------------------------- polling
    private void startPolling() {
        if (polling) {
            return;
        }
        polling = true;
        ui.post(poller);
    }

    private void stopPolling() {
        polling = false;
        pollingBusy = false;
        ui.removeCallbacks(poller);
    }

    private void refreshAll() {
        if (!githubVisible || pollingBusy) {
            return;
        }
        final String owner = activeOwner;
        final String repo = activeRepo;
        final String pat = activePat;
        if (owner == null || repo == null || pat == null) {
            return;
        }
        pollingBusy = true;
        new Thread(() -> {
            JSONObject state = null;
            String stateError = null;
            try {
                state = fetchState(pat);
            } catch (Exception exc) {
                stateError = "state.json: " + message(exc);
            }

            Boolean running = null;
            String runError = null;
            JSONObject botRun = null;
            try {
                HttpResult result = request("GET", runsUrl(), pat, null);
                if (result.code == 200) {
                    JSONObject payload = new JSONObject(result.body);
                    botRun = findBotRun(payload);
                    running = botRun != null;
                } else if (result.code == 401) {
                    runError = "PAT rejected by GitHub.";
                } else {
                    runError = "runs HTTP " + result.code;
                }
            } catch (Exception exc) {
                runError = "runs: " + message(exc);
            }

            final JSONObject finalState = state;
            final String finalStateError = stateError;
            final Boolean finalRunning = running;
            final String finalRunError = runError;

            ui.post(() -> {
                pollingBusy = false;
                if (!githubVisible) {
                    return;
                }
                if (finalState != null) {
                    lastState = finalState;
                    applyState(finalState);
                }
                if (finalRunning != null) {
                    lastRunning = finalRunning;
                    if (finalRunning) {
                        setStatus("RUNNING", GREEN);
                    } else {
                        setStatus("IDLE", MUTED);
                    }
                }
                renderProcess();
                if (finalRunError != null) {
                    setNotice(finalRunError, RED);
                } else if (finalStateError != null) {
                    setNotice(finalStateError, AMBER);
                }
            });
        }).start();
    }

    private JSONObject findBotRun(JSONObject payload) {
        JSONArray runs = payload.optJSONArray("workflow_runs");
        if (runs == null) {
            return null;
        }
        for (int index = 0; index < runs.length(); index++) {
            JSONObject run = runs.optJSONObject(index);
            if (run == null) {
                continue;
            }
            String path = run.optString("path", "");
            if (path.contains("mt5_bot.yml")) {
                return run;
            }
        }
        return null;
    }

    private void applyState(JSONObject state) {
        JSONObject ai = state.optJSONObject("ai");
        JSONObject symbols = state.optJSONObject("symbols");
        if ((ai == null || ai.length() == 0) && symbols != null) {
            java.util.Iterator<String> keys = symbols.keys();
            if (keys.hasNext()) {
                JSONObject symbol = symbols.optJSONObject(keys.next());
                if (symbol != null) {
                    ai = symbol.optJSONObject("ai");
                    if (ai == null || ai.length() == 0) {
                        JSONObject flip = symbol.optJSONObject("flip");
                        if (flip != null) {
                            ai = flip.optJSONObject("ai");
                        }
                    }
                }
            }
        }
        double probability = ai == null ? 0.0 : ai.optDouble("probability", 0.0);
        String regime = ai == null ? "—" : ai.optString("regime", "—");
        JSONObject swing = swingOf(state);
        if ((ai == null || ai.length() == 0) && swing != null) {
            probability = swing.optDouble("probability", 0.0);
            String side = swing.optString("model_side", "").trim();
            String swingState = swing.optString("state", "").trim();
            String label = "SWING";
            if (side.length() > 0) {
                label += " " + side;
            }
            if (swingState.length() > 0) {
                label += " · " + swingState;
            }
            regime = label;
        }
        ghAi.setText(probability > 0 ? pct(probability) : "—");
        ghRegime.setText(regime.length() == 0 ? "—" : regime);
        boolean chop = regime.toUpperCase(Locale.US).contains("CHOP");
        ghRegime.setTextColor(chop ? AMBER : VIOLET);
        if (gauge != null) {
            gauge.setProbability((float) probability);
            gauge.setAccent(chop ? AMBER : CYAN);
        }

        JSONObject growth = state.optJSONObject("growth");
        if (growth == null) {
            ghWinRate.setText("—");
            ghMult.setText("—");
            ghStreak.setText("—");
            ghCycles.setText("—");
        } else {
            double winRate = growth.optDouble("win_rate", 0.0);
            double multiplier = growth.optDouble("multiplier", 1.0);
            int streak = growth.optInt("streak", 0);
            int cycles = growth.optInt("cycles", 0);
            ghWinRate.setText(String.format(Locale.US, "%.0f%%", winRate));
            ghWinRate.setTextColor(winRate >= 50 ? GREEN : AMBER);
            ghMult.setText(String.format(Locale.US, "x%.2f", multiplier));
            ghMult.setTextColor(multiplier >= 1.0 ? CYAN : AMBER);
            ghStreak.setText(streak > 0 ? "+" + streak : String.valueOf(streak));
            ghStreak.setTextColor(streak >= 0 ? VIOLET : RED);
            ghCycles.setText(String.valueOf(cycles));
        }

        double volume = 0.0;
        double notional = 0.0;
        JSONArray baskets = state.optJSONArray("baskets");
        if (baskets != null) {
            for (int index = 0; index < baskets.length(); index++) {
                JSONObject basket = baskets.optJSONObject(index);
                if (basket == null) {
                    continue;
                }
                double basketVolume = basket.optDouble("volume", 0.0);
                double average = basket.optDouble("avg_entry", 0.0);
                volume += basketVolume;
                notional += basketVolume * average;
            }
        }
        if (volume <= 0) {
            volume = state.optDouble("total_volume", 0.0);
        }
        double average = volume > 0 ? notional / volume : 0.0;
        ghAvg.setText(average > 0 ? money(average) : "—");
        ghVolume.setText(String.format(Locale.US, "%.2f lots", volume));
        ghVolume.setTextColor(volume > 0 ? AMBER : MUTED);

        JSONObject account = state.optJSONObject("account");
        double equity = account == null ? 0.0 : account.optDouble("equity", 0.0);
        double balance = account == null ? 0.0 : account.optDouble("balance", 0.0);
        ghEquity.setText("Equity " + money(equity) + "\nBalance " + money(balance));
        ghEquity.setTextColor(equity >= balance ? GREEN : AMBER);

        JSONObject daily = state.optJSONObject("daily");
        double drawdown = daily == null ? 0.0 : daily.optDouble("drawdown_pct", 0.0);
        boolean halted = daily != null && daily.optBoolean("halted", false);
        ghDrawdown.setText(
                String.format(Locale.US, "%.2f%%", drawdown)
                        + (halted ? "  HALTED" : "")
        );
        ghDrawdown.setTextColor(halted ? RED : (drawdown >= 10 ? AMBER : GREEN));

        JSONArray pending = state.optJSONArray("pending_orders");
        int pendingCount = pending == null ? 0 : pending.length();
        ghPending.setText(String.valueOf(pendingCount));
        ghPending.setTextColor(pendingCount > 0 ? PINK : MUTED);

        String updated = state.optString("updated_at", "");
        if (updated.length() > 16) {
            updated = updated.substring(0, 16).replace('T', ' ');
        }
        ghUpdated.setText("updated " + (updated.length() == 0 ? "—" : updated));

        applyChart(state);
        applyAiInsights(state);
        applyFeed(state);
    }

    private void applyChart(JSONObject state) {
        if (priceChart == null) {
            return;
        }
        JSONObject symbol = firstSymbol(state);
        JSONArray chart = symbol == null ? null : symbol.optJSONArray("chart");
        double entry = 0.0;
        double stop = 0.0;
        JSONArray baskets = state.optJSONArray("baskets");
        if (baskets != null && baskets.length() > 0) {
            JSONObject basket = baskets.optJSONObject(0);
            if (basket != null) {
                entry = basket.optDouble("avg_entry", 0.0);
                JSONArray positions = basket.optJSONArray("positions");
                if (positions != null && positions.length() > 0) {
                    JSONObject position = positions.optJSONObject(0);
                    if (position != null) {
                        stop = position.optDouble("sl", 0.0);
                    }
                }
            }
        }
        JSONArray pending = state.optJSONArray("pending_orders");
        int bars = chart == null ? 0 : chart.length();
        String chartSymbol = firstSymbolName(state);
        if (chartSymbol.length() == 0) {
            chartSymbol = "—";
        }
        priceChart.setData(chart, entry, stop, pending,
                chartSymbol + " · M1 · " + bars + " bars");
        if (ghChartTag != null) {
            String tag = "M1 · " + bars + " bars";
            if (entry > 0) {
                tag += String.format(Locale.US, " · E %.2f", entry);
            }
            ghChartTag.setText(tag);
            ghChartTag.setTextColor(entry > 0 ? CYAN : MUTED);
        }
    }

    private void applyAiInsights(JSONObject state) {
        if (ghAiInsights == null) {
            return;
        }
        JSONObject ai = aiOf(state);
        JSONObject swing = swingOf(state);
        if ((ai == null || ai.length() == 0) && swing != null) {
            JSONObject confluence = swing.optJSONObject("confluence");
            String w1 = swing.optString("w1_bias", "—");
            String h4 = swing.optString("h4_bias", "—");
            String side = swing.optString("model_side", "");
            double cotZ = swing.optDouble("cot_z", 0.0);
            double conf = confluence == null
                    ? 0.0
                    : confluence.optDouble("confidence", 0.0);
            double gate = swing.optDouble("threshold", 0.0);
            String verdict = side.length() == 0 ? "no side" : side;
            ghAiInsights.setText(String.format(
                    Locale.US,
                    "W1 %s  ·  H4 %s  ·  COT %+.2f%n"
                            + "%s  ·  conf %s  ·  gate %.2f",
                    w1, h4, cotZ, verdict,
                    conf > 0 ? pct(conf) : "—", gate
            ));
            ghAiInsights.setTextColor(0xFFD7E2EE);
            return;
        }
        JSONObject symbol = firstSymbol(state);
        JSONObject flip = symbol == null ? null : symbol.optJSONObject("flip");
        JSONObject decision = flip == null ? null : flip.optJSONObject("decision");
        JSONObject features = ai == null ? null : ai.optJSONObject("features");
        JSONObject skill = ai == null ? null : ai.optJSONObject("skill");
        double ofi = features == null ? 0.0 : features.optDouble("ofi", 0.0);
        double atr = flip == null ? 0.0 : flip.optDouble("atr", 0.0);
        double score = skill == null ? 0.0 : skill.optDouble("skill", 0.0);
        String regime = ai == null ? "—" : ai.optString("regime", "—");
        boolean trusted = decision == null || decision.optBoolean("ai_trusted", true);
        ghAiInsights.setText(String.format(
                Locale.US,
                "OFI %+.2f  ·  ATR %.2f  ·  %s%nskill %+.1f%%  ·  %s",
                ofi, atr, regime, score * 100.0,
                trusted ? "model voting" : "model muted"));
        ghAiInsights.setTextColor(trusted ? 0xFFD7E2EE : AMBER);
    }

    private void applyFeed(JSONObject state) {
        if (ghFeed == null) {
            return;
        }
        ghFeed.removeAllViews();
        ArrayList<String[]> rows = new ArrayList<>();
        JSONArray journal = state.optJSONArray("trade_journal");
        if (journal != null) {
            for (int index = 0; index < journal.length(); index++) {
                JSONObject trade = journal.optJSONObject(index);
                if (trade == null) {
                    continue;
                }
                String time = trade.optString("time", "");
                double profit = trade.optDouble("profit", 0.0);
                String text = String.format(
                        Locale.US,
                        "%s  %-4s %.2f %s @ %s  %s  %+.2f",
                        clockOf(time),
                        trade.optString("side", "—"),
                        trade.optDouble("volume", 0.0),
                        trade.optString("symbol", ""),
                        money(trade.optDouble("entry", 0.0)),
                        trade.optString("reason", ""),
                        profit);
                rows.add(new String[]{time, text,
                        String.valueOf(profit >= 0 ? GREEN : RED)});
            }
        }
        JSONArray actions = state.optJSONArray("actions");
        if (actions != null) {
            for (int index = 0; index < actions.length(); index++) {
                JSONObject action = actions.optJSONObject(index);
                if (action == null) {
                    continue;
                }
                String kind = action.optString("action", "");
                String time = action.optString("time", "");
                String line = "";
                int color = MUTED;
                if ("open".equals(kind) || "place".equals(kind)) {
                    line = String.format(
                            Locale.US,
                            "%s  %s %-4s %.2f %s @ %s  %s",
                            clockOf(time),
                            kind.toUpperCase(Locale.US),
                            action.optString("side", "—"),
                            action.optDouble("volume", 0.0),
                            action.optString("symbol", ""),
                            money(action.optDouble("price", 0.0)),
                            action.optString("comment", ""));
                    color = action.optString("side", "").equals("BUY")
                            ? GREEN : ORANGE;
                } else if ("basket_close".equals(kind)) {
                    double profit = action.optDouble("profit", 0.0);
                    line = String.format(
                            Locale.US,
                            "%s  CLOSE %-4s %s  %+.2f",
                            clockOf(time),
                            action.optString("direction", "—"),
                            action.optString("reason", ""),
                            profit);
                    color = profit >= 0 ? GREEN : RED;
                } else if ("flip_skip".equals(kind)
                        || "symbol_error".equals(kind)) {
                    line = String.format(
                            Locale.US,
                            "%s  %s  %s",
                            clockOf(time),
                            kind.toUpperCase(Locale.US),
                            action.optString("reason",
                                    action.optString("error", "")));
                }
                if (line.length() > 0) {
                    rows.add(new String[]{time, line, String.valueOf(color)});
                }
            }
        }
        rows.sort((a, b) -> b[0].compareTo(a[0]));
        int limit = Math.min(10, rows.size());
        if (limit == 0) {
            TextView empty = new TextView(this);
            empty.setText("no trades yet — desk is flat");
            empty.setTextColor(MUTED);
            empty.setTextSize(11);
            ghFeed.addView(empty);
            return;
        }
        for (int index = 0; index < limit; index++) {
            String[] row = rows.get(index);
            TextView line = new TextView(this);
            line.setText(row[1]);
            line.setTextColor(Integer.parseInt(row[2]));
            line.setTextSize(10);
            line.setTypeface(Typeface.MONOSPACE);
            line.setPadding(0, dp(3), 0, dp(3));
            ghFeed.addView(line);
        }
    }

    private String clockOf(String iso) {
        if (iso != null && iso.length() >= 16) {
            return iso.substring(11, 16);
        }
        return "--:--";
    }

    private void setStatus(String text, int color) {
        ghStatus.setText(text);
        stylePill(ghStatus, color);
        if (hud != null) {
            hud.setAccent(color);
        }
        if (gauge != null) {
            gauge.setAccent(color);
        }
        if ("RUNNING".equals(text)) {
            startPulse();
        } else {
            stopPulse();
        }
    }

    // ------------------------------------------------------------ process
    private static class ProcessInfo {
        final String phase;
        final String sub;
        final String detail;
        final int accent;
        final float energy;
        final float speed;

        ProcessInfo(String phase, String sub, String detail,
                    int accent, float energy, float speed) {
            this.phase = phase;
            this.sub = sub;
            this.detail = detail;
            this.accent = accent;
            this.energy = energy;
            this.speed = speed;
        }
    }

    private void setTransient(String phase, String sub, int accent, long millis) {
        transientPhase = phase;
        transientSub = sub;
        transientAccent = accent;
        transientUntil = System.currentTimeMillis() + millis;
    }

    private JSONObject firstSymbol(JSONObject state) {
        if (state == null) {
            return null;
        }
        JSONObject symbols = state.optJSONObject("symbols");
        if (symbols == null) {
            return null;
        }
        java.util.Iterator<String> keys = symbols.keys();
        while (keys.hasNext()) {
            JSONObject symbol = symbols.optJSONObject(keys.next());
            if (symbol != null) {
                return symbol;
            }
        }
        return null;
    }

    private String firstSymbolName(JSONObject state) {
        if (state == null) {
            return "";
        }
        JSONObject symbols = state.optJSONObject("symbols");
        if (symbols == null) {
            return "";
        }
        java.util.Iterator<String> keys = symbols.keys();
        return keys.hasNext() ? keys.next() : "";
    }

    private JSONObject swingOf(JSONObject state) {
        JSONObject symbol = firstSymbol(state);
        return symbol == null ? null : symbol.optJSONObject("swing");
    }

    private JSONObject aiOf(JSONObject state) {
        if (state == null) {
            return null;
        }
        JSONObject ai = state.optJSONObject("ai");
        if (ai != null && ai.length() > 0) {
            return ai;
        }
        JSONObject symbol = firstSymbol(state);
        if (symbol == null) {
            return null;
        }
        ai = symbol.optJSONObject("ai");
        if (ai != null && ai.length() > 0) {
            return ai;
        }
        JSONObject flip = symbol.optJSONObject("flip");
        return flip == null ? null : flip.optJSONObject("ai");
    }

    private long stateAgeMs(JSONObject state) {
        if (state == null) {
            return -1L;
        }
        String raw = state.optString("updated_at", "");
        if (raw.length() == 0) {
            return -1L;
        }
        try {
            SimpleDateFormat format = new SimpleDateFormat(
                    "yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US);
            Date date = format.parse(raw);
            if (date == null) {
                return -1L;
            }
            return Math.max(0L, System.currentTimeMillis() - date.getTime());
        } catch (Exception exc) {
            return -1L;
        }
    }

    private boolean isStructural(String reason) {
        if (reason == null) {
            return false;
        }
        return reason.contains("structure")
                || reason.contains("choch")
                || reason.contains("fake_break")
                || reason.contains("sweep")
                || reason.contains("htf2")
                || reason.contains("m1_htf")
                || reason.contains("range_")
                || reason.contains("bos");
    }

    private String humanReason(String reason) {
        if (reason == null || reason.length() == 0) {
            return "Waiting for the next setup.";
        }
        switch (reason) {
            case "ofi_below_threshold":
                return "Order flow is quiet — waiting for pressure.";
            case "ofi_not_persistent":
                return "Flow flipped against the move — holding.";
            case "m1_htf_conflict":
                return "M1 and M5 disagree — no clean direction.";
            case "htf2_conflict":
                return "M15 disagrees — waiting for alignment.";
            case "ai_chop":
                return "AI entropy high — sitting out the chop.";
            case "ai_disagrees":
                return "AI disagrees with the trigger — holding.";
            case "structure_conflict":
                return "Structure opposes the entry — waiting for a CHoCH.";
            case "fake_break_high":
                return "Sweep at the highs — refusing to buy the wick.";
            case "fake_break_low":
                return "Sweep at the lows — refusing to sell the wick.";
            case "range_high_exhaustion":
                return "Price stretched at range high — no chase.";
            case "range_low_exhaustion":
                return "Price stretched at range low — no chase.";
            case "micro_ofi_not_aligned":
                return "Micro price and flow not aligned — waiting.";
            case "trend_not_aligned":
                return "Candle trend not aligned — waiting.";
            case "cooldown_after_stop":
                return "Post-stop cooldown — letting the tape reset.";
            case "cycle_cooldown":
                return "Cycle cooldown — resetting before the next shot.";
            case "loss_guard":
                return "Loss guard — same-side entry blocked.";
            case "ofi_warming_up":
                return "Building the order-flow window.";
            case "choch_break":
                return "CHoCH confirmed — placing the entry.";
            case "choch_m5_conflict":
                return "M5 conflicts with the CHoCH — holding.";
            case "choch_m5_unavailable":
                return "M5 not ready for the CHoCH — waiting.";
            case "atr_below_threshold":
                return "Volatility too low — waiting for range.";
            case "micro_price_unavailable":
            case "trend_unavailable":
            case "htf2_unavailable":
                return "Data not ready — waiting.";
            case "ok":
                return "Conditions aligned — executing.";
            default:
                return "Waiting — " + reason.replace('_', ' ') + ".";
        }
    }

    private int trendColor(String trend) {
        if ("UP".equals(trend)) {
            return GREEN;
        }
        if ("DOWN".equals(trend)) {
            return RED;
        }
        if ("MIXED".equals(trend)) {
            return AMBER;
        }
        return MUTED;
    }

    private int eventColor(String event) {
        if (event == null) {
            return MUTED;
        }
        if (event.contains("CHOCH")) {
            return CYAN;
        }
        if (event.contains("BOS")) {
            return PINK;
        }
        if (event.contains("SWEEP")) {
            return ORANGE;
        }
        return VIOLET;
    }

    private int secondaryFor(int accent) {
        if (accent == GREEN) {
            return CYAN;
        }
        if (accent == RED) {
            return ORANGE;
        }
        if (accent == AMBER) {
            return PINK;
        }
        if (accent == CYAN) {
            return VIOLET;
        }
        if (accent == VIOLET) {
            return PINK;
        }
        if (accent == MUTED) {
            return BLUE;
        }
        return VIOLET;
    }

    private ProcessInfo deriveProcess(JSONObject state, Boolean running) {
        long now = System.currentTimeMillis();
        if (transientPhase != null) {
            boolean expired = now >= transientUntil;
            boolean matched = ("WAKING".equals(transientPhase)
                    && Boolean.TRUE.equals(running))
                    || ("STOPPING".equals(transientPhase)
                    && Boolean.FALSE.equals(running));
            if (expired || matched) {
                transientPhase = null;
            } else {
                return new ProcessInfo(
                        transientPhase,
                        transientSub,
                        "waiting for telemetry",
                        transientAccent,
                        0.65f,
                        0.9f
                );
            }
        }
        if (state == null) {
            if (Boolean.TRUE.equals(running)) {
                return new ProcessInfo(
                        "WAKING",
                        "Runner is up — waiting for the first state.",
                        "no telemetry yet",
                        AMBER,
                        0.55f,
                        0.8f
                );
            }
            return new ProcessInfo(
                    "SLEEPING",
                    "No active run — the bot is flat and idle.",
                    "telemetry offline",
                    MUTED,
                    0.2f,
                    0.3f
            );
        }

        long age = stateAgeMs(state);
        boolean active = Boolean.TRUE.equals(running);
        if (running == null) {
            active = age >= 0 && age < 120000L;
        }

        JSONObject daily = state.optJSONObject("daily");
        if (daily != null && daily.optBoolean("halted", false)) {
            String why = daily.optString("halt_reason", "daily drawdown cap");
            return new ProcessInfo(
                    "HALTED",
                    "Daily guard tripped — the bot is locked.",
                    "halted · " + why,
                    RED,
                    0.35f,
                    0.15f
            );
        }

        JSONObject symbol = firstSymbol(state);
        JSONObject flip = symbol == null ? null : symbol.optJSONObject("flip");
        JSONArray baskets = state.optJSONArray("baskets");
        if ((baskets == null || baskets.length() == 0) && symbol != null) {
            baskets = symbol.optJSONArray("baskets");
        }
        int basketCount = baskets == null ? 0 : baskets.length();
        String flipState = flip == null ? "" : flip.optString("state", "");
        boolean open = basketCount > 0 || "OPEN".equals(flipState);
        String side = flip == null ? "" : flip.optString("side", "");
        double profit = flip == null ? 0.0 : flip.optDouble("basket_profit", 0.0);
        double tp = flip == null ? 8.0 : flip.optDouble("tp_usd", 8.0);
        double sl = flip == null ? 12.0 : flip.optDouble("sl_usd", 12.0);
        JSONObject trail = flip == null ? null : flip.optJSONObject("trail");

        if (open) {
            boolean trailing = profit > 0.01;
            String label = trailing ? "TRAILING" : "IN TRADE";
            String exitLine;
            if (tp > 0.0) {
                exitLine = "TP " + money(tp);
            } else {
                double peak = trail == null ? 0.0 : trail.optDouble("peak", 0.0);
                double floor = trail == null ? 0.0 : trail.optDouble("floor", 0.0);
                exitLine = trail != null && trail.optBoolean("armed", false)
                        ? "TRAIL " + signedMoney(peak) + " → " + signedMoney(floor)
                        : "TRAIL arms +" + money(2.0);
            }
            String sub = (side.length() == 0 ? "Basket" : side + " basket")
                    + " " + signedMoney(profit)
                    + "  ·  " + exitLine
                    + "  ·  SL " + money(sl);
            return new ProcessInfo(
                    label,
                    sub,
                    "basket open · " + basketCount + " position"
                            + (basketCount == 1 ? "" : "s"),
                    profit > 0 ? GREEN : (profit < 0 ? RED : CYAN),
                    1.0f,
                    1.35f
            );
        }

        double cooldown = flip == null ? 0.0 : flip.optDouble("cooldown_left", 0.0);
        double cycle = flip == null ? 0.0 : flip.optDouble("cycle_left", 0.0);
        double lossGuard = flip == null
                ? 0.0
                : flip.optDouble("loss_guard_left", 0.0);
        if (cooldown > 0.5) {
            return new ProcessInfo(
                    "COOLDOWN",
                    "Post-stop cooldown — letting the tape reset.",
                    String.format(Locale.US, "%.0fs left", cooldown),
                    VIOLET,
                    0.45f,
                    0.35f
            );
        }
        if (cycle > 0.5) {
            return new ProcessInfo(
                    "COOLDOWN",
                    "Cycle cooldown — resetting before the next shot.",
                    String.format(Locale.US, "%.0fs left", cycle),
                    VIOLET,
                    0.45f,
                    0.35f
            );
        }
        if (lossGuard > 0.5) {
            return new ProcessInfo(
                    "LOSS GUARD",
                    "Loss guard — same-side entry blocked.",
                    String.format(Locale.US, "%.0fs left", lossGuard),
                    ORANGE,
                    0.5f,
                    0.4f
            );
        }

        if (active && age >= 0 && age > 180000L) {
            return new ProcessInfo(
                    "SYNCING",
                    "Runner is alive — waiting for fresh state.",
                    "last sync " + (age / 1000L) + "s ago",
                    AMBER,
                    0.55f,
                    0.7f
            );
        }

        JSONObject lastRun = state.optJSONObject("last_run");
        String lastStatus = lastRun == null
                ? ""
                : lastRun.optString("status", "");
        if ("error".equalsIgnoreCase(lastStatus)
                || "failed".equalsIgnoreCase(lastStatus)) {
            String error = lastRun.optString("error", "");
            return new ProcessInfo(
                    "FAULT",
                    "The last loop reported an error.",
                    error.length() == 0 ? "see state" : error,
                    RED,
                    0.6f,
                    0.45f
            );
        }

        if (!active) {
            String updated = state.optString("updated_at", "");
            if (updated.length() > 16) {
                updated = updated.substring(0, 16).replace('T', ' ');
            }
            return new ProcessInfo(
                    "SLEEPING",
                    "No active run — the bot is flat and idle.",
                    updated.length() == 0 ? "telemetry idle" : "last state " + updated,
                    MUTED,
                    0.2f,
                    0.3f
            );
        }

        JSONObject decision = flip == null
                ? null
                : flip.optJSONObject("decision");
        String reason = decision == null
                ? "warming_up"
                : decision.optString("wait_reason", "warming_up");
        String detail = detailLine(state, flip, reason);
        if ("ENTER".equals(flipState) || "choch_break".equals(reason)
                || "ok".equals(reason)) {
            return new ProcessInfo(
                    "ARMING",
                    humanReason(reason),
                    detail,
                    AMBER,
                    0.9f,
                    1.2f
            );
        }
        boolean hunting = isStructural(reason);
        return new ProcessInfo(
                hunting ? "HUNTING" : "SCANNING",
                humanReason(reason),
                detail,
                hunting ? AMBER : CYAN,
                hunting ? 0.8f : 0.55f,
                hunting ? 1.05f : 0.7f
        );
    }

    private String detailLine(JSONObject state, JSONObject flip, String reason) {
        JSONObject ai = aiOf(state);
        double ofi = flip == null ? 0.0 : flip.optDouble("ofi_mean", 0.0);
        double entropy = ai == null ? 0.0 : ai.optDouble("entropy", 0.0);
        long samples = ai == null ? 0L : ai.optLong("samples", 0L);
        String bias = flip == null ? "" : flip.optString("side", "");
        return (bias.length() == 0 ? "" : "bias " + bias + "  ·  ")
                + "reason " + reason
                + "  ·  ofi " + String.format(Locale.US, "%+.3f", ofi)
                + "  ·  entropy " + String.format(Locale.US, "%.3f", entropy)
                + "  ·  " + samples + " samples";
    }

    private void renderProcess() {
        if (ghProcess == null) {
            return;
        }
        ProcessInfo info = deriveProcess(lastState, lastRunning);
        ghProcess.setText(info.phase);
        ghProcess.setTextColor(info.accent);
        ghProcessSub.setText(info.sub);
        ghProcessReason.setText(
                info.detail == null || info.detail.length() == 0
                        ? "telemetry"
                        : info.detail
        );

        int secondary = secondaryFor(info.accent);
        if (processAccent != null) {
            GradientDrawable bar = new GradientDrawable(
                    GradientDrawable.Orientation.LEFT_RIGHT,
                    new int[]{info.accent, secondary, info.accent}
            );
            bar.setCornerRadius(dp(2));
            processAccent.setBackground(bar);
        }
        if (processPulse != null) {
            processPulse.setAccent(info.accent, info.energy);
        }
        if (hud != null) {
            hud.setAccent(info.accent);
        }
        if (gauge != null) {
            gauge.setAccent(info.accent);
        }
        if (aura != null) {
            aura.setProcess(info.accent, secondary, info.energy, info.speed);
        }
        buildProcessChips(info.accent);
    }

    private void buildProcessChips(int accent) {
        if (ghProcessChips == null) {
            return;
        }
        SpannableStringBuilder chips = new SpannableStringBuilder();
        JSONObject state = lastState;
        if (state == null) {
            appendChip(chips, "M1 —", MUTED);
            appendChip(chips, "M5 —", MUTED);
            appendChip(chips, "M15 —", MUTED);
            appendChip(chips, "H1 —", MUTED);
            ghProcessChips.setText(chips);
            return;
        }
        JSONObject symbol = firstSymbol(state);
        JSONObject flip = symbol == null ? null : symbol.optJSONObject("flip");
        JSONObject market = flip == null
                ? null
                : flip.optJSONObject("market_structure");
        JSONObject decision = flip == null
                ? null
                : flip.optJSONObject("decision");
        JSONObject m1 = market == null ? null : market.optJSONObject("m1");
        JSONObject m5 = market == null ? null : market.optJSONObject("m5");
        JSONObject m15 = market == null ? null : market.optJSONObject("m15");
        JSONObject h1 = market == null ? null : market.optJSONObject("h1");
        String t1 = m1 == null
                ? (decision == null ? "—" : decision.optString("m1", "—"))
                : m1.optString("trend", "—");
        String t5 = m5 == null
                ? (decision == null ? "—" : decision.optString("m5", "—"))
                : m5.optString("trend", "—");
        String t15 = m15 == null
                ? (decision == null ? "—" : decision.optString("m15", "—"))
                : m15.optString("trend", "—");
        String t3 = h1 == null
                ? (decision == null ? "—" : decision.optString("h1", "—"))
                : h1.optString("trend", "—");
        appendChip(chips, "M1 " + t1, trendColor(t1));
        appendChip(chips, "M5 " + t5, trendColor(t5));
        appendChip(chips, "M15 " + t15, trendColor(t15));
        appendChip(chips, "H1 " + t3, trendColor(t3));
        JSONObject timeframe = flip == null
                ? null
                : flip.optJSONObject("timeframe");
        String primary = timeframe == null
                ? ""
                : timeframe.optString("primary", "");
        String session = timeframe == null
                ? ""
                : timeframe.optString("session", "");
        if (primary.length() > 0) {
            appendChip(
                    chips,
                    "TF " + primary + (session.length() > 0 ? " " + session : ""),
                    accent
            );
        }

        // Desk profile: the bot can run as a meta-order desk instead of a
        // one-candle scalper.  The chip says which regime is live, the
        // window it is allowed to work in, and how many child orders the
        // meta-order can hold.
        JSONObject config = state.optJSONObject("config");
        String profile = config == null
                ? ""
                : config.optString("flip_profile", "");
        if (profile.startsWith("inst")) {
            int slices = config.optInt("flip_inst_slices", 0);
            appendChip(
                    chips,
                    "INST H1" + (slices > 0 ? " x" + slices : ""),
                    accent
            );
            String windows = config.optString("flip_inst_windows", "");
            if (windows.length() > 0) {
                appendChip(
                        chips,
                        "WIN " + windows.replace(',', ' '),
                        MUTED
                );
            }
            JSONArray openBaskets = state.optJSONArray("baskets");
            int levels = 0;
            if (openBaskets != null && openBaskets.length() > 0) {
                JSONObject first = openBaskets.optJSONObject(0);
                if (first != null) {
                    levels = first.optInt("levels", 0);
                }
            }
            if (levels > 0 && slices > 0) {
                appendChip(
                        chips,
                        "META " + levels + "/" + slices,
                        levels >= slices ? AMBER : GREEN
                );
            }
        }

        // The learned model is a guest on the desk.  It only gets a vote
        // while its own Brier skill is non-negative; when it is not, the
        // chip says so instead of quietly steering the bot.
        if (decision != null && decision.has("ai_trusted")) {
            boolean aiTrusted = decision.optBoolean("ai_trusted", true);
            double aiSkill = decision.optDouble("ai_skill", 0.0);
            if (!aiTrusted) {
                appendChip(chips, "AI MUTED " + pct(aiSkill), AMBER);
            } else {
                appendChip(chips, "AI LIVE " + pct(aiSkill), GREEN);
            }
        }

        String event = flip == null
                ? ""
                : flip.optString(
                        "structure_event",
                        market == null ? "" : market.optString("event", "")
                );
        if (event.length() > 0) {
            appendChip(chips, event.replace('_', ' '), eventColor(event));
        }
        int sweep = flip == null
                ? 0
                : flip.optInt(
                        "structure_sweep",
                        market == null ? 0 : market.optInt("sweep", 0)
                );
        appendChip(
                chips,
                "SWEEP " + (sweep > 0 ? "HIGH" : (sweep < 0 ? "LOW" : "NONE")),
                sweep != 0 ? ORANGE : MUTED
        );

        // Smart-money read: dealing-range zone, live order block, imbalance,
        // and the one-glance confluence score.  All of it comes straight from
        // structure.m1.smc in state.json, so the phone never guesses.
        JSONObject smc = m1 == null ? null : m1.optJSONObject("smc");
        JSONObject pd = smc == null ? null : smc.optJSONObject("pd");
        String zone = pd == null ? "" : pd.optString("zone", "");
        if (zone.length() > 0) {
            int zoneColor = MUTED;
            if ("PREMIUM".equals(zone)) {
                zoneColor = RED;
            } else if ("DISCOUNT".equals(zone)) {
                zoneColor = GREEN;
            }
            appendChip(chips, "PD " + zone, zoneColor);
        }
        JSONObject blocks = smc == null
                ? null
                : smc.optJSONObject("order_blocks");
        JSONObject bullBlock = blocks == null
                ? null
                : blocks.optJSONObject("bull");
        JSONObject bearBlock = blocks == null
                ? null
                : blocks.optJSONObject("bear");
        if (bullBlock != null && !bullBlock.optBoolean("mitigated", false)) {
            appendChip(
                    chips,
                    "OB+ " + atr(bullBlock.optDouble("dist_atr", 0.0)),
                    GREEN
            );
        }
        if (bearBlock != null && !bearBlock.optBoolean("mitigated", false)) {
            appendChip(
                    chips,
                    "OB- " + atr(bearBlock.optDouble("dist_atr", 0.0)),
                    RED
            );
        }
        JSONObject gaps = smc == null ? null : smc.optJSONObject("fvg");
        JSONObject bullGap = gaps == null ? null : gaps.optJSONObject("bull");
        JSONObject bearGap = gaps == null ? null : gaps.optJSONObject("bear");
        boolean bullGapLive = bullGap != null && !bullGap.optBoolean("filled", false);
        boolean bearGapLive = bearGap != null && !bearGap.optBoolean("filled", false);
        if (bullGapLive) {
            appendChip(chips, "FVG+", GREEN_DARK);
        }
        if (bearGapLive) {
            appendChip(chips, "FVG-", RED);
        }
        JSONObject confluence = smc == null
                ? null
                : smc.optJSONObject("confluence");
        if (confluence != null) {
            double score = confluence.optDouble("score", 0.0);
            String bias = confluence.optString("bias", "");
            String label = "SMC " + (score > 0 ? "+" : "")
                    + String.format(Locale.US, "%.1f", score)
                    + (bias.length() > 0 ? " " + bias : "");
            int scoreColor = score >= 1.0 ? GREEN : (score <= -1.0 ? RED : AMBER);
            appendChip(chips, label, scoreColor);
        }

        JSONObject ai = aiOf(state);
        double probability = ai == null
                ? 0.0
                : ai.optDouble("probability", 0.0);
        double entropy = ai == null ? 0.0 : ai.optDouble("entropy", 0.0);
        long samples = ai == null ? 0L : ai.optLong("samples", 0L);
        if (samples != lastSamples) {
            lastSampleGain = lastSamples < 0
                    ? 0
                    : (int) Math.max(0L, Math.min(9999L, samples - lastSamples));
            lastSamples = samples;
        }
        appendChip(
                chips,
                "AI " + (probability > 0 ? pct(probability) : "—"),
                probability >= 0.5 ? GREEN : RED
        );
        appendChip(
                chips,
                "E " + String.format(Locale.US, "%.2f", entropy),
                entropy >= 0.85 ? AMBER : CYAN
        );
        appendChip(
                chips,
                "N " + samples + (lastSampleGain > 0 ? " +" + lastSampleGain : ""),
                accent
        );
        int featureCount = ai == null ? 0 : ai.optInt("feature_count", 0);
        if (featureCount > 0) {
            appendChip(chips, "F" + featureCount, MUTED);
        }
        // Self-score: how often the model has actually been right, and how the
        // realised baskets have gone.  This is the model grading itself, not
        // the dashboard guessing.
        JSONObject skill = ai == null ? null : ai.optJSONObject("skill");
        if (skill != null && skill.optInt("labels", 0) > 0) {
            double hit = skill.optDouble("hit_rate", 0.5);
            appendChip(
                    chips,
                    "HIT " + pct(hit),
                    hit >= 0.5 ? GREEN : RED
            );
            double brier = skill.optDouble("brier", 0.25);
            appendChip(
                    chips,
                    "B " + String.format(Locale.US, "%.3f", brier),
                    brier < 0.25 ? CYAN : AMBER
            );
        }
        JSONObject tradeSkill = ai == null
                ? null
                : ai.optJSONObject("trade_skill");
        if (tradeSkill != null && tradeSkill.optInt("trades", 0) > 0) {
            double pf = tradeSkill.optDouble("profit_factor", 0.0);
            appendChip(
                    chips,
                    "PF " + String.format(Locale.US, "%.2f", pf),
                    pf >= 1.0 ? GREEN : RED
            );
        }
        // Basket profit trail: the peak the basket has banked and the floor
        // that now protects it.  tp_usd is 0, so there is no fixed cap.
        JSONObject trail = flip == null ? null : flip.optJSONObject("trail");
        if (trail != null && trail.optBoolean("enabled", false)) {
            double peak = trail.optDouble("peak", 0.0);
            double floor = trail.optDouble("floor", 0.0);
            boolean armed = trail.optBoolean("armed", false);
            if (peak > 0.0) {
                appendChip(chips, "TPK " + signedMoney(peak), CYAN);
            }
            if (armed) {
                appendChip(chips, "TRL " + signedMoney(floor), GREEN);
            }
        }
        ghProcessChips.setText(chips);
    }

    private void appendChip(SpannableStringBuilder builder, String text, int color) {
        if (builder.length() > 0) {
            builder.append("   ");
        }
        int start = builder.length();
        builder.append(text);
        builder.setSpan(
                new ForegroundColorSpan(color),
                start,
                builder.length(),
                Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
        );
    }

    private String signedMoney(double value) {
        return (value >= 0 ? "+" : "-")
                + money(Math.abs(value));
    }

    private void startPulse() {
        stopPulse();
        pulse = ValueAnimator.ofObject(new ArgbEvaluator(), GREEN, CYAN, VIOLET);
        pulse.setDuration(1400);
        pulse.setRepeatMode(ValueAnimator.REVERSE);
        pulse.setRepeatCount(ValueAnimator.INFINITE);
        pulse.addUpdateListener(
                animation -> stylePill(ghStatus, (int) animation.getAnimatedValue()));
        pulse.start();
    }

    private void stopPulse() {
        if (pulse != null) {
            pulse.cancel();
            pulse = null;
        }
    }

    private void setNotice(String text, int color) {
        ghNotice.setTextColor(color);
        ghNotice.setText(text);
    }

    // ---------------------------------------------------------- start/stop
    private void setActionsEnabled(boolean enabled) {
        ghStart.setEnabled(enabled);
        ghStop.setEnabled(enabled);
        ghStart.setAlpha(enabled ? 1f : 0.5f);
        ghStop.setAlpha(enabled ? 1f : 0.5f);
    }

    private void startBot() {
        setActionsEnabled(false);
        setNotice("Sending START…", MUTED);
        setTransient(
                "WAKING",
                "Dispatching the runner — waiting for the first state.",
                AMBER,
                25000L
        );
        renderProcess();
        new Thread(() -> {
            try {
                JSONObject inputs = new JSONObject();
                inputs.put("action", "trade");
                inputs.put("dry_run", "false");
                boolean swing = "swing".equals(ghProfile);
                inputs.put("profile", ghProfile);
                inputs.put(
                        "symbols",
                        swing
                                ? "GOLD,GBPJPY,USDJPY,AUDUSD,NZDUSD,USDCAD,US100,EURGBP"
                                : "GOLD"
                );
                if (activeLogin != null && activeLogin.length() > 0
                        && activePassword != null
                        && activePassword.length() > 0
                        && activeMt5Server != null
                        && activeMt5Server.length() > 0) {
                    inputs.put("mt5_login", activeLogin);
                    inputs.put("mt5_password", activePassword);
                    inputs.put("mt5_server", activeMt5Server);
                }
                JSONObject body = new JSONObject();
                body.put("ref", "main");
                body.put("inputs", inputs);
                HttpResult result = request(
                        "POST",
                        repoBase() + "/actions/workflows/mt5_bot.yml/dispatches",
                        activePat,
                        body.toString()
                );
                ui.post(() -> {
                    if (result.code == 204) {
                        setNotice("START dispatched. Runner is queuing.", GREEN);
                        setStatus("QUEUED", AMBER);
                        ui.postDelayed(this::refreshAll, 2500);
                    } else {
                        setNotice(
                                "START failed: HTTP " + result.code + " "
                                        + shortBody(result.body),
                                RED
                        );
                    }
                    setActionsEnabled(true);
                });
            } catch (Exception exc) {
                ui.post(() -> {
                    setNotice("START failed: " + message(exc), RED);
                    setActionsEnabled(true);
                });
            }
        }).start();
    }

    private void stopBot() {
        if (activeOwner == null || activeOwner.length() == 0) {
            activeOwner = prefs.getString("owner", "");
        }
        if (activeRepo == null || activeRepo.length() == 0) {
            activeRepo = prefs.getString("repo", "");
        }
        if (activePat == null || activePat.length() == 0) {
            activePat = secure.get("gh_pat", "");
        }
        if (activeOwner.length() == 0 || activeRepo.length() == 0
                || activePat.length() == 0) {
            setNotice("STOP failed: GitHub repo or PAT is not configured.", RED);
            return;
        }
        setActionsEnabled(false);
        setNotice("Stopping the active run…", MUTED);
        setTransient(
                "STOPPING",
                "Cancelling the active run.",
                RED,
                25000L
        );
        renderProcess();
        new Thread(() -> {
            try {
                HttpResult runs = request("GET", runsUrl(), activePat, null);
                if (runs.code != 200) {
                    dispatchStopFallback("runs HTTP " + runs.code);
                    return;
                }
                JSONArray array = new JSONObject(runs.body)
                        .optJSONArray("workflow_runs");
                int cancelled = 0;
                int lastId = 0;
                if (array != null) {
                    for (int index = 0; index < array.length(); index++) {
                        JSONObject run = array.optJSONObject(index);
                        if (run == null) {
                            continue;
                        }
                        String path = run.optString("path", "");
                        if (!path.contains("mt5_bot.yml")) {
                            continue;
                        }
                        int id = run.optInt("id", 0);
                        if (id == 0) {
                            continue;
                        }
                        HttpResult cancel = request(
                                "POST",
                                repoBase() + "/actions/runs/" + id + "/cancel",
                                activePat,
                                null
                        );
                        if (cancel.code == 202 || cancel.code == 204) {
                            cancelled += 1;
                            lastId = id;
                        }
                    }
                }
                if (cancelled == 0) {
                    dispatchStopFallback("no active mt5_bot.yml run");
                    return;
                }
                final int runId = lastId;
                ui.post(() -> {
                    setNotice("CANCELLING run " + runId + "…", AMBER);
                    setStatus("CANCELLING", AMBER);
                    waitForRunStop(runId, 0);
                });
            } catch (Exception exc) {
                dispatchStopFallback(message(exc));
            }
        }).start();
    }

    private void dispatchStopFallback(String why) {
        try {
            JSONObject inputs = new JSONObject();
            inputs.put("action", "check");
            inputs.put("dry_run", "true");
            inputs.put("symbols", "GOLD");
            JSONObject body = new JSONObject();
            body.put("ref", "main");
            body.put("inputs", inputs);
            HttpResult result = request(
                    "POST",
                    repoBase() + "/actions/workflows/mt5_bot.yml/dispatches",
                    activePat,
                    body.toString()
            );
            ui.post(() -> {
                if (result.code == 204) {
                    setNotice(
                            "STOP requested (" + why + "). "
                                    + "A replacement run is cancelling the old one.",
                            AMBER
                    );
                    setStatus("CANCELLING", AMBER);
                    ui.postDelayed(() -> {
                        setActionsEnabled(true);
                        refreshAll();
                    }, 20000);
                } else {
                    setNotice(
                            "STOP failed: " + why + " / dispatch HTTP "
                                    + result.code,
                            RED
                    );
                    setActionsEnabled(true);
                }
            });
        } catch (Exception exc) {
            ui.post(() -> {
                setNotice("STOP failed: " + message(exc), RED);
                setActionsEnabled(true);
            });
        }
    }

    private void waitForRunStop(int runId, int attempt) {
        new Thread(() -> {
            try {
                HttpResult result = request(
                        "GET",
                        repoBase() + "/actions/runs/" + runId,
                        activePat,
                        null
                );
                boolean finished = false;
                String status = "";
                if (result.code == 200) {
                    JSONObject run = new JSONObject(result.body);
                    status = run.optString("status", "");
                    finished = "completed".equals(status);
                }
                final boolean done = finished;
                final String state = status;
                ui.post(() -> {
                    if (done) {
                        setNotice("STOPPED. Runner is down.", GREEN);
                        setStatus("IDLE", MUTED);
                        setActionsEnabled(true);
                        refreshAll();
                    } else if (attempt >= 20) {
                        setNotice(
                                "STOP still cancelling ("
                                        + (state.length() == 0 ? "unknown" : state)
                                        + "). Check GitHub.",
                                AMBER
                        );
                        setActionsEnabled(true);
                    } else {
                        setNotice(
                                "CANCELLING… "
                                        + (state.length() == 0 ? "waiting" : state),
                                AMBER
                        );
                        ui.postDelayed(
                                () -> waitForRunStop(runId, attempt + 1),
                                2000
                        );
                    }
                });
            } catch (Exception exc) {
                ui.post(() -> {
                    setNotice("STOP poll failed: " + message(exc), RED);
                    setActionsEnabled(true);
                });
            }
        }).start();
    }

    // ---------------------------------------------------------------- http
    private static class HttpResult {
        final int code;
        final String body;

        HttpResult(int code, String body) {
            this.code = code;
            this.body = body == null ? "" : body;
        }
    }

    private HttpResult request(
            String method, String url, String bearer, String body
    ) throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(url).openConnection();
        conn.setConnectTimeout(15000);
        conn.setReadTimeout(20000);
        conn.setRequestMethod(method);
        conn.setInstanceFollowRedirects(true);
        conn.setRequestProperty("Accept", "application/vnd.github+json");
        conn.setRequestProperty("X-GitHub-Api-Version", "2022-11-28");
        conn.setRequestProperty("User-Agent", "UltimateFlipper-Android");
        if (bearer != null && bearer.length() > 0) {
            conn.setRequestProperty("Authorization", "Bearer " + bearer);
        }
        if (body != null) {
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json");
            byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
            conn.setFixedLengthStreamingMode(bytes.length);
            try (OutputStream out = conn.getOutputStream()) {
                out.write(bytes);
            }
        }
        int code = conn.getResponseCode();
        InputStream stream = code >= 400
                ? conn.getErrorStream() : conn.getInputStream();
        String text = stream == null ? "" : read(stream);
        conn.disconnect();
        return new HttpResult(code, text);
    }

    private String read(InputStream stream) throws Exception {
        StringBuilder builder = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                builder.append(line);
            }
        }
        return builder.toString();
    }

    private String shortBody(String body) {
        if (body == null) {
            return "";
        }
        String clean = body.replace('\n', ' ').trim();
        return clean.length() > 160 ? clean.substring(0, 160) : clean;
    }

    private String message(Exception exc) {
        String msg = exc.getMessage();
        return msg == null ? exc.getClass().getSimpleName() : msg;
    }

    private String money(double value) {
        return String.format(Locale.US, "$%,.2f", value);
    }

    private String pct(double value) {
        return String.format(Locale.US, "%.1f%%", value * 100.0);
    }

    /** Distance in ATR, always with an explicit sign, e.g. "+0.2", "-1.4". */
    private String atr(double value) {
        return String.format(Locale.US, "%+.1f", value);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private int dp(float value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private FrameLayout.LayoutParams full() {
        return new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT);
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private LinearLayout.LayoutParams weight() {
        return new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
    }

    // --------------------------------------------------------------- bridge
    private class Bridge {
        @JavascriptInterface
        public void reconfigure() {
            if (hasGithubConfig()) {
                return; // locked build: credentials cannot be edited or cleared
            }
            ui.post(() -> {
                stopPolling();
                prefs.edit().clear().apply();
                secure.remove("agent_token");
                secure.remove("gh_pat");
                secure.remove("mt5_password");
                activeServer = null;
                activeToken = null;
                web.loadUrl("about:blank");
                showSetup("");
            });
        }

        @JavascriptInterface
        public String version() {
            return "2.0";
        }
    }

    // --------------------------------------------------------------- lifecycle
    @Override
    public void onBackPressed() {
        if (githubVisible) {
            showSetup("");
            return;
        }
        if (web.getVisibility() == View.VISIBLE && web.canGoBack()) {
            web.goBack();
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onPause() {
        stopPolling();
        if (web != null) {
            web.onPause();
        }
        super.onPause();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (web != null) {
            web.onResume();
        }
        if (githubVisible) {
            startPolling();
        }
    }

    @Override
    protected void onDestroy() {
        stopPolling();
        stopPulse();
        if (web != null) {
            web.loadUrl("about:blank");
            web.destroy();
        }
        super.onDestroy();
    }

    // ------------------------------------------------------------ animation
    private class AuraView extends View {
        private final Paint spritePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint vignettePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint hazePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Random random = new Random(20261205L);
        private final Light[] lights = new Light[20];
        private final RectF dst = new RectF();
        private Bitmap baseGlow;
        private Bitmap[] palette = new Bitmap[14];
        private int paletteAccent = 0;
        private int paletteSecondary = 0;
        private int accent = CYAN;
        private int secondary = VIOLET;
        private float energy = 0.55f;
        private float speed = 0.8f;
        private float time = 0f;
        private long lastFrame = 0L;
        private Shader vignette;
        private ValueAnimator animator;

        AuraView(Context context) {
            super(context);
            spritePaint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.ADD));
            hazePaint.setXfermode(new PorterDuffXfermode(PorterDuff.Mode.ADD));
            linePaint.setStyle(Paint.Style.STROKE);
            linePaint.setStrokeWidth(dp(1));
            linePaint.setStrokeCap(Paint.Cap.ROUND);
            ringPaint.setStyle(Paint.Style.STROKE);
            ringPaint.setStrokeWidth(dp(1));
            vignettePaint.setStyle(Paint.Style.FILL);
            seedLights();
            buildBaseGlow();
            buildPalette();
        }

        private void seedLights() {
            for (int index = 0; index < lights.length; index++) {
                Light light = new Light();
                light.x = random.nextFloat();
                light.y = random.nextFloat();
                float angle = random.nextFloat() * (float) (Math.PI * 2.0);
                float velocity = 0.008f + random.nextFloat() * 0.030f;
                light.vx = (float) Math.cos(angle) * velocity;
                light.vy = (float) Math.sin(angle) * velocity;
                light.radius = 0.07f + random.nextFloat() * 0.20f;
                if (index < 4) {
                    light.radius = 0.24f + random.nextFloat() * 0.20f;
                    light.vx *= 0.45f;
                    light.vy *= 0.45f;
                }
                light.phase = random.nextFloat() * (float) (Math.PI * 2.0);
                light.alpha = 0.22f + random.nextFloat() * 0.72f;
                light.mix = random.nextFloat();
                lights[index] = light;
            }
        }

        private void buildBaseGlow() {
            int size = 128;
            baseGlow = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
            Canvas canvas = new Canvas(baseGlow);
            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
            paint.setShader(new RadialGradient(
                    size / 2f,
                    size / 2f,
                    size / 2f,
                    new int[]{0xFFFFFFFF, 0x7AFFFFFF, 0x00FFFFFF},
                    new float[]{0f, 0.30f, 1f},
                    Shader.TileMode.CLAMP
            ));
            canvas.drawCircle(size / 2f, size / 2f, size / 2f, paint);
        }

        private int blend(int first, int second, float amount) {
            float t = Math.max(0f, Math.min(1f, amount));
            int red = (int) (Color.red(first)
                    + (Color.red(second) - Color.red(first)) * t);
            int green = (int) (Color.green(first)
                    + (Color.green(second) - Color.green(first)) * t);
            int blue = (int) (Color.blue(first)
                    + (Color.blue(second) - Color.blue(first)) * t);
            return Color.rgb(red, green, blue);
        }

        private Bitmap tinted(Bitmap source, int color) {
            Bitmap bitmap = Bitmap.createBitmap(
                    source.getWidth(),
                    source.getHeight(),
                    Bitmap.Config.ARGB_8888
            );
            Canvas canvas = new Canvas(bitmap);
            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
            paint.setColorFilter(new PorterDuffColorFilter(
                    color,
                    PorterDuff.Mode.SRC_IN
            ));
            canvas.drawBitmap(source, 0f, 0f, paint);
            return bitmap;
        }

        private void buildPalette() {
            if (paletteAccent == accent
                    && paletteSecondary == secondary
                    && palette[0] != null) {
                return;
            }
            paletteAccent = accent;
            paletteSecondary = secondary;
            for (int index = 0; index < palette.length; index++) {
                float mix = index / (float) (palette.length - 1);
                palette[index] = tinted(baseGlow, blend(accent, secondary, mix));
            }
        }

        void start() {
            if (animator != null) {
                return;
            }
            lastFrame = SystemClock.uptimeMillis();
            animator = ValueAnimator.ofFloat(0f, 1f);
            animator.setDuration(1000L);
            animator.setRepeatCount(ValueAnimator.INFINITE);
            animator.setInterpolator(new LinearInterpolator());
            animator.addUpdateListener(animation -> {
                if (isShown()) {
                    invalidate();
                }
            });
            animator.start();
        }

        void setProcess(int accentColor, int secondaryColor,
                        float nextEnergy, float nextSpeed) {
            if (accent != accentColor || secondary != secondaryColor) {
                accent = accentColor;
                secondary = secondaryColor;
                buildPalette();
            }
            energy = Math.max(0.12f, Math.min(1f, nextEnergy));
            speed = Math.max(0.15f, Math.min(1.6f, nextSpeed));
            invalidate();
        }

        @Override
        protected void onSizeChanged(int width, int height, int oldWidth, int oldHeight) {
            super.onSizeChanged(width, height, oldWidth, oldHeight);
            if (width > 0 && height > 0) {
                vignette = new RadialGradient(
                        width / 2f,
                        height * 0.38f,
                        Math.max(width, height) * 0.78f,
                        new int[]{0x00000000, 0x00000000, 0xA0000000},
                        new float[]{0f, 0.56f, 1f},
                        Shader.TileMode.CLAMP
                );
            }
        }

        @Override
        protected void onDraw(Canvas canvas) {
            int width = getWidth();
            int height = getHeight();
            if (width == 0 || height == 0 || baseGlow == null) {
                return;
            }
            long now = SystemClock.uptimeMillis();
            if (lastFrame == 0L) {
                lastFrame = now;
            }
            float dt = Math.min(0.05f, (now - lastFrame) / 1000f);
            lastFrame = now;
            time += dt * speed;

            float min = Math.min(width, height);
            for (Light light : lights) {
                light.x += light.vx * dt * speed;
                light.y += light.vy * dt * speed;
                light.phase += dt * (0.25f + light.alpha * 0.55f) * speed;
                if (light.x < -0.28f) {
                    light.x = 1.28f;
                } else if (light.x > 1.28f) {
                    light.x = -0.28f;
                }
                if (light.y < -0.28f) {
                    light.y = 1.28f;
                } else if (light.y > 1.28f) {
                    light.y = -0.28f;
                }
                float pulse = 0.68f + 0.32f * (float) Math.sin(light.phase);
                float alpha = Math.max(0f, Math.min(1f,
                        light.alpha * energy * pulse));
                float radius = light.radius * min * (0.86f + 0.14f * pulse);
                float px = light.x * width;
                float py = light.y * height;
                int index = (int) (light.mix * (palette.length - 1));
                index = Math.max(0, Math.min(palette.length - 1, index));
                Bitmap sprite = palette[index];
                if (sprite == null) {
                    continue;
                }

                linePaint.setColor(accent);
                linePaint.setAlpha((int) (alpha * 58f));
                canvas.drawLine(
                        px - light.vx * min * 18f,
                        py - light.vy * min * 18f,
                        px,
                        py,
                        linePaint
                );

                dst.set(
                        px - radius * 1.75f,
                        py - radius * 1.75f,
                        px + radius * 1.75f,
                        py + radius * 1.75f
                );
                hazePaint.setAlpha((int) (alpha * 52f));
                canvas.drawBitmap(sprite, null, dst, hazePaint);

                dst.set(
                        px - radius,
                        py - radius,
                        px + radius,
                        py + radius
                );
                spritePaint.setAlpha((int) (alpha * 255f));
                canvas.drawBitmap(sprite, null, dst, spritePaint);
            }

            ringPaint.setColor(accent);
            for (int index = 0; index < 2; index++) {
                float ring = ((time * 0.16f) + index * 0.5f) % 1f;
                float radius = min * (0.08f + ring * 0.58f);
                ringPaint.setAlpha((int) ((1f - ring) * 34f * energy));
                canvas.drawCircle(width / 2f, height * 0.30f, radius, ringPaint);
            }

            linePaint.setColor(accent);
            linePaint.setAlpha((int) (18f * energy));
            float scanY = ((time * 0.11f) % 1f) * height;
            canvas.drawLine(0f, scanY, width, scanY, linePaint);

            if (vignette != null) {
                vignettePaint.setShader(vignette);
                canvas.drawRect(0f, 0f, width, height, vignettePaint);
            }
        }

        private class Light {
            float x;
            float y;
            float vx;
            float vy;
            float radius;
            float phase;
            float alpha;
            float mix;
        }
    }

    private class PulseLine extends View {
        private final Paint line = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint glow = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint dot = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path path = new Path();
        private float phase = 0f;
        private int accent = CYAN;
        private float energy = 0.55f;
        private ValueAnimator animator;

        PulseLine(Context context) {
            super(context);
            setLayerType(LAYER_TYPE_SOFTWARE, null);
            line.setStyle(Paint.Style.STROKE);
            line.setStrokeWidth(dp(1.5f));
            line.setStrokeCap(Paint.Cap.ROUND);
            glow.setStyle(Paint.Style.STROKE);
            glow.setStrokeWidth(dp(4));
            glow.setStrokeCap(Paint.Cap.ROUND);
            glow.setMaskFilter(new BlurMaskFilter(dp(7), BlurMaskFilter.Blur.NORMAL));
            dot.setStyle(Paint.Style.FILL);
        }

        void start() {
            if (animator != null) {
                return;
            }
            animator = ValueAnimator.ofFloat(0f, 1f);
            animator.setDuration(2200L);
            animator.setRepeatCount(ValueAnimator.INFINITE);
            animator.setInterpolator(new LinearInterpolator());
            animator.addUpdateListener(animation -> {
                phase = (float) animation.getAnimatedValue();
                invalidate();
            });
            animator.start();
        }

        void setAccent(int color, float nextEnergy) {
            accent = color;
            energy = Math.max(0.15f, Math.min(1f, nextEnergy));
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            int width = getWidth();
            int height = getHeight();
            if (width == 0 || height == 0) {
                return;
            }
            path.reset();
            float center = height / 2f;
            float amplitude = height * 0.30f * energy;
            path.moveTo(0f, center);
            for (float x = 0f; x <= width; x += dp(2)) {
                float t = x / (float) width;
                float y = center
                        + (float) Math.sin(t * Math.PI * 5f + phase * Math.PI * 2f)
                        * amplitude
                        + (float) Math.sin(t * Math.PI * 11f - phase * Math.PI * 4f)
                        * amplitude * 0.28f;
                path.lineTo(x, y);
            }
            glow.setColor(accent);
            glow.setAlpha((int) (70f * energy));
            canvas.drawPath(path, glow);
            line.setColor(accent);
            line.setAlpha(210);
            canvas.drawPath(path, line);

            float head = (phase * width) % width;
            float t = head / (float) width;
            float y = center
                    + (float) Math.sin(t * Math.PI * 5f + phase * Math.PI * 2f)
                    * amplitude
                    + (float) Math.sin(t * Math.PI * 11f - phase * Math.PI * 4f)
                    * amplitude * 0.28f;
            dot.setColor(accent);
            dot.setAlpha(245);
            dot.setMaskFilter(new BlurMaskFilter(dp(5), BlurMaskFilter.Blur.NORMAL));
            canvas.drawCircle(head, y, dp(2.4f), dot);
        }
    }

    private class HudView extends View {
        private final Paint ring = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint dot = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint sweep = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint scan = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint glow = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float phase = 0f;
        private int accent = GREEN;
        private ValueAnimator animator;

        HudView(Context context) {
            super(context);
            setLayerType(LAYER_TYPE_SOFTWARE, null);
            ring.setStyle(Paint.Style.STROKE);
            ring.setStrokeWidth(dp(1));
            dot.setStyle(Paint.Style.FILL);
            sweep.setStyle(Paint.Style.STROKE);
            sweep.setStrokeWidth(dp(2));
            sweep.setStrokeCap(Paint.Cap.ROUND);
            scan.setStrokeWidth(dp(1));
            glow.setStyle(Paint.Style.FILL);
        }

        void start() {
            if (animator != null) {
                return;
            }
            animator = ValueAnimator.ofFloat(0f, 1f);
            animator.setDuration(9000);
            animator.setRepeatCount(ValueAnimator.INFINITE);
            animator.setInterpolator(new LinearInterpolator());
            animator.addUpdateListener(animation -> {
                phase = (float) animation.getAnimatedValue();
                invalidate();
            });
            animator.start();
        }

        void setAccent(int color) {
            accent = color;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            int width = getWidth();
            int height = getHeight();
            if (width == 0 || height == 0) {
                return;
            }
            float cx = width / 2f;
            float cy = height * 0.30f;
            float base = Math.min(width, height) * 0.19f;

            glow.setColor(accent);
            glow.setAlpha(38);
            glow.setMaskFilter(new BlurMaskFilter(dp(42), BlurMaskFilter.Blur.NORMAL));
            canvas.drawCircle(cx, cy, base * 1.45f, glow);

            for (int index = 0; index < 4; index++) {
                float wobble = (float) Math.sin(phase * Math.PI * 2 + index) * dp(4);
                float radius = base + index * dp(24) + wobble;
                ring.setColor(accent);
                ring.setAlpha(76 - index * 15);
                canvas.drawCircle(cx, cy, radius, ring);
            }

            sweep.setColor(accent);
            sweep.setAlpha(200);
            float start = phase * 360f;
            canvas.drawArc(
                    new RectF(cx - base, cy - base, cx + base, cy + base),
                    start, 86, false, sweep);

            for (int index = 0; index < 6; index++) {
                double angle = phase * Math.PI * 2 + index * Math.PI / 3.0;
                float radius = base + dp(50);
                float x = cx + (float) Math.cos(angle) * radius;
                float y = cy + (float) Math.sin(angle) * radius;
                dot.setColor(accent);
                dot.setAlpha(210 - index * 24);
                canvas.drawCircle(x, y, dp(3), dot);
            }

            float scanY = (phase * height * 1.6f) % height;
            scan.setColor(accent);
            scan.setAlpha(34);
            canvas.drawLine(0, scanY, width, scanY, scan);
            super.onDraw(canvas);
        }
    }

    private class GaugeView extends View {
        private final Paint track = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint arc = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint halo = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint tick = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint needle = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint center = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float shown = 0.5f;
        private float target = 0.5f;
        private float phase = 0f;
        private int accent = CYAN;
        private ValueAnimator morph;
        private ValueAnimator spin;

        GaugeView(Context context) {
            super(context);
            setLayerType(LAYER_TYPE_SOFTWARE, null);
            track.setStyle(Paint.Style.STROKE);
            track.setStrokeWidth(dp(11));
            track.setColor(0x33FFFFFF);
            track.setStrokeCap(Paint.Cap.ROUND);
            arc.setStyle(Paint.Style.STROKE);
            arc.setStrokeWidth(dp(11));
            arc.setStrokeCap(Paint.Cap.ROUND);
            halo.setStyle(Paint.Style.STROKE);
            halo.setStrokeWidth(dp(24));
            halo.setStrokeCap(Paint.Cap.ROUND);
            tick.setStyle(Paint.Style.STROKE);
            tick.setStrokeWidth(dp(2));
            needle.setStyle(Paint.Style.STROKE);
            needle.setStrokeWidth(dp(3));
            needle.setStrokeCap(Paint.Cap.ROUND);
            center.setStyle(Paint.Style.FILL);
        }

        void start() {
            if (spin != null) {
                return;
            }
            spin = ValueAnimator.ofFloat(0f, 1f);
            spin.setDuration(5200);
            spin.setRepeatCount(ValueAnimator.INFINITE);
            spin.setInterpolator(new LinearInterpolator());
            spin.addUpdateListener(animation -> {
                phase = (float) animation.getAnimatedValue();
                invalidate();
            });
            spin.start();
        }

        void setAccent(int color) {
            accent = color;
            invalidate();
        }

        void setProbability(float probability) {
            target = Math.max(0f, Math.min(1f, probability));
            if (morph != null) {
                morph.cancel();
            }
            morph = ValueAnimator.ofFloat(shown, target);
            morph.setDuration(760);
            morph.addUpdateListener(animation -> {
                shown = (float) animation.getAnimatedValue();
                invalidate();
            });
            morph.start();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            int width = getWidth();
            int height = getHeight();
            if (width == 0 || height == 0) {
                return;
            }
            float cx = width / 2f;
            float cy = height / 2f;
            float radius = Math.min(width, height) / 2f - dp(16);
            RectF oval = new RectF(cx - radius, cy - radius, cx + radius, cy + radius);

            canvas.drawArc(oval, -90, 360, false, track);

            halo.setColor(accent);
            halo.setAlpha(55);
            halo.setMaskFilter(new BlurMaskFilter(dp(16), BlurMaskFilter.Blur.NORMAL));
            canvas.drawArc(oval, -90, 360 * shown, false, halo);

            arc.setColor(accent);
            arc.setAlpha(235);
            canvas.drawArc(oval, -90, 360 * shown, false, arc);

            int ticks = 48;
            for (int index = 0; index < ticks; index++) {
                double angle = Math.toRadians(-90 + index * (360.0 / ticks));
                float inner = radius - dp(7);
                float outer = radius - dp(2);
                float x1 = cx + (float) Math.cos(angle) * inner;
                float y1 = cy + (float) Math.sin(angle) * inner;
                float x2 = cx + (float) Math.cos(angle) * outer;
                float y2 = cy + (float) Math.sin(angle) * outer;
                tick.setColor(index <= shown * ticks ? accent : 0x33FFFFFF);
                tick.setAlpha(index <= shown * ticks ? 190 : 90);
                canvas.drawLine(x1, y1, x2, y2, tick);
            }

            double needleAngle = Math.toRadians(-90 + 360 * shown);
            float needleLength = radius * 0.66f;
            needle.setColor(accent);
            needle.setAlpha(240);
            canvas.drawLine(
                    cx,
                    cy,
                    cx + (float) Math.cos(needleAngle) * needleLength,
                    cy + (float) Math.sin(needleAngle) * needleLength,
                    needle);

            float pulse = 1f + (float) Math.sin(phase * Math.PI * 2) * 0.35f;
            center.setColor(accent);
            center.setAlpha(230);
            canvas.drawCircle(cx, cy, dp(4) * pulse, center);

            double orbit = phase * Math.PI * 2;
            float ox = cx + (float) Math.cos(orbit) * radius;
            float oy = cy + (float) Math.sin(orbit) * radius;
            center.setColor(accent);
            center.setAlpha(255);
            canvas.drawCircle(ox, oy, dp(4), center);
            super.onDraw(canvas);
        }
    }
}
