package com.kanha.ultimateflipper;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Candlestick panel for the last published bars.
 *
 * The bot already ships a compact M1 series inside state.json (symbol.chart),
 * so the phone never has to call a market data API. Overlays are fed from the
 * same snapshot: average entry, broker stop and any pending orders.
 */
public class CandleChartView extends View {

    private static final int BG = Color.rgb(9, 14, 22);
    private static final int GRID = Color.rgb(24, 34, 48);
    private static final int UP = Color.rgb(52, 211, 153);
    private static final int DOWN = Color.rgb(248, 113, 113);
    private static final int TXT = Color.rgb(139, 154, 172);
    private static final int ENTRY = Color.rgb(34, 211, 238);
    private static final int STOP = Color.rgb(251, 113, 133);
    private static final int PENDING = Color.rgb(251, 191, 36);

    private static final class Candle {
        float open;
        float high;
        float low;
        float close;
        long time;
    }

    private final List<Candle> candles = new ArrayList<>();
    private final List<Float> pendingPrices = new ArrayList<>();
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF box = new RectF();
    private float entry;
    private float stop;
    private String tag = "";

    public CandleChartView(Context context) {
        super(context);
        init();
    }

    public CandleChartView(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    private void init() {
        setBackgroundColor(BG);
        text.setTextSize(dp(9));
        text.setTypeface(android.graphics.Typeface.MONOSPACE);
        text.setColor(TXT);
    }

    private float dp(float value) {
        return value * getResources().getDisplayMetrics().density;
    }

    public void setData(JSONArray chart, double entryPrice, double stopPrice,
                        JSONArray pending, String label) {
        candles.clear();
        pendingPrices.clear();
        entry = (float) entryPrice;
        stop = (float) stopPrice;
        tag = label == null ? "" : label;
        if (chart != null) {
            // The published series is chronological; keep the newest 80 bars
            // so the bodies stay wide enough to read on a phone.
            int start = Math.max(0, chart.length() - 80);
            for (int i = start; i < chart.length(); i++) {
                JSONObject bar = chart.optJSONObject(i);
                if (bar == null) {
                    continue;
                }
                Candle candle = new Candle();
                candle.open = (float) bar.optDouble("open", 0.0);
                candle.high = (float) bar.optDouble("high", 0.0);
                candle.low = (float) bar.optDouble("low", 0.0);
                candle.close = (float) bar.optDouble("close", 0.0);
                candle.time = bar.optLong("time", 0L);
                if (candle.high > 0 && candle.low > 0) {
                    candles.add(candle);
                }
            }
        }
        if (pending != null) {
            for (int i = 0; i < pending.length(); i++) {
                JSONObject order = pending.optJSONObject(i);
                if (order == null) {
                    continue;
                }
                double price = order.optDouble("price_open", 0.0);
                if (price > 0) {
                    pendingPrices.add((float) price);
                }
            }
        }
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float width = getWidth();
        float height = getHeight();
        float right = dp(54);
        float top = dp(8);
        float bottom = height - dp(16);
        float left = dp(4);

        paint.setStyle(Paint.Style.FILL);
        paint.setColor(BG);
        canvas.drawRect(0, 0, width, height, paint);

        if (candles.isEmpty()) {
            text.setTextAlign(Paint.Align.CENTER);
            canvas.drawText("waiting for candles", width / 2f, height / 2f, text);
            return;
        }

        float low = Float.MAX_VALUE;
        float high = -Float.MAX_VALUE;
        for (Candle candle : candles) {
            low = Math.min(low, candle.low);
            high = Math.max(high, candle.high);
        }
        for (float value : overlayValues()) {
            if (value > 0) {
                low = Math.min(low, value);
                high = Math.max(high, value);
            }
        }
        if (high <= low) {
            high = low + 1f;
        }
        float pad = (high - low) * 0.08f;
        low -= pad;
        high += pad;
        float span = high - low;

        // Grid + right-hand price scale.
        paint.setStrokeWidth(dp(0.6f));
        paint.setColor(GRID);
        text.setTextAlign(Paint.Align.RIGHT);
        for (int line = 0; line <= 3; line++) {
            float y = top + (bottom - top) * line / 3f;
            canvas.drawLine(left, y, width - right, y, paint);
            float price = high - span * line / 3f;
            canvas.drawText(String.format(Locale.US, "%.2f", price),
                    width - dp(4), y + dp(3), text);
        }

        float step = (width - right - left) / Math.max(1, candles.size());
        float body = Math.max(dp(1.5f), step * 0.62f);

        for (int i = 0; i < candles.size(); i++) {
            Candle candle = candles.get(i);
            float x = left + step * (i + 0.5f);
            float yHigh = map(candle.high, low, span, top, bottom);
            float yLow = map(candle.low, low, span, top, bottom);
            float yOpen = map(candle.open, low, span, top, bottom);
            float yClose = map(candle.close, low, span, top, bottom);
            boolean up = candle.close >= candle.open;
            paint.setColor(up ? UP : DOWN);
            paint.setStrokeWidth(dp(1f));
            canvas.drawLine(x, yHigh, x, yLow, paint);
            paint.setStyle(Paint.Style.FILL);
            float topY = Math.min(yOpen, yClose);
            float bottomY = Math.max(yOpen, yClose);
            if (bottomY - topY < dp(1f)) {
                bottomY = topY + dp(1f);
            }
            canvas.drawRect(x - body / 2f, topY, x + body / 2f, bottomY, paint);
        }

        // Dashed overlays: average entry, broker stop, working orders.
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(dp(1.1f));
        if (entry > 0) {
            drawLevel(canvas, width, left, right, top, bottom, low, span,
                    entry, ENTRY, String.format(Locale.US, "E %.2f", entry),
                    new DashPathEffect(new float[]{dp(6), dp(4)}, 0));
        }
        if (stop > 0) {
            drawLevel(canvas, width, left, right, top, bottom, low, span,
                    stop, STOP, String.format(Locale.US, "SL %.2f", stop),
                    new DashPathEffect(new float[]{dp(3), dp(3)}, 0));
        }
        for (float value : pendingPrices) {
            if (value <= 0) {
                continue;
            }
            drawLevel(canvas, width, left, right, top, bottom, low, span,
                    value, PENDING,
                    String.format(Locale.US, "P %.2f", value),
                    new DashPathEffect(new float[]{dp(2), dp(4)}, 0));
        }

        // Last price tag.
        Candle last = candles.get(candles.size() - 1);
        float lastY = map(last.close, low, span, top, bottom);
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(last.close >= last.open ? UP : DOWN);
        paint.setPathEffect(null);
        canvas.drawLine(left, lastY, width - right, lastY,
                strokeOf(paint, dp(0.7f)));
        box.set(width - right - dp(52), lastY - dp(7),
                width - dp(2), lastY + dp(7));
        canvas.drawRect(box, paint);
        text.setColor(Color.rgb(6, 12, 18));
        text.setTextAlign(Paint.Align.RIGHT);
        canvas.drawText(String.format(Locale.US, "%.2f", last.close),
                width - dp(5), lastY + dp(3), text);

        if (tag.length() > 0) {
            text.setColor(TXT);
            text.setTextAlign(Paint.Align.LEFT);
            canvas.drawText(tag, left + dp(2), top + dp(9), text);
        }

        // Clock edges so the series has a time anchor without a full axis.
        text.setColor(TXT);
        text.setTextAlign(Paint.Align.LEFT);
        canvas.drawText(clock(candles.get(0).time), left + dp(2),
                height - dp(4), text);
        text.setTextAlign(Paint.Align.RIGHT);
        canvas.drawText(clock(candles.get(candles.size() - 1).time),
                width - right, height - dp(4), text);
    }

    private List<Float> overlayValues() {
        List<Float> values = new ArrayList<>();
        if (entry > 0) {
            values.add(entry);
        }
        if (stop > 0) {
            values.add(stop);
        }
        values.addAll(pendingPrices);
        return values;
    }

    private Paint strokeOf(Paint source, float width) {
        Paint line = new Paint(source);
        line.setStyle(Paint.Style.STROKE);
        line.setStrokeWidth(width);
        return line;
    }

    private void drawLevel(Canvas canvas, float width, float left, float right,
                           float top, float bottom, float low, float span,
                           float price, int color, String label,
                           DashPathEffect dash) {
        if (price < low || price > low + span) {
            return;
        }
        float y = map(price, low, span, top, bottom);
        paint.setStyle(Paint.Style.STROKE);
        paint.setColor(color);
        paint.setPathEffect(dash);
        canvas.drawLine(left, y, width - right, y, paint);
        paint.setPathEffect(null);
        text.setColor(color);
        text.setTextAlign(Paint.Align.LEFT);
        canvas.drawText(label, left + dp(2), y - dp(3), text);
    }

    private String clock(long epochSeconds) {
        if (epochSeconds <= 0) {
            return "";
        }
        java.text.SimpleDateFormat format = new java.text.SimpleDateFormat(
                "HH:mm", Locale.US);
        format.setTimeZone(java.util.TimeZone.getTimeZone("UTC"));
        return format.format(new java.util.Date(epochSeconds * 1000L));
    }

    private float map(float price, float low, float span, float top, float bottom) {
        return bottom - (price - low) / span * (bottom - top);
    }
}
