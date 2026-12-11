package com.kanha.ultimateflipper;

import android.content.SharedPreferences;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;

import java.nio.charset.StandardCharsets;
import java.security.KeyStore;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/**
 * AES-GCM storage backed by the Android Keystore.
 *
 * Secrets never touch SharedPreferences in plaintext.  The key material lives
 * inside the keystore and cannot be exported; the preference value is only
 * {@code enc:<iv>:<ciphertext>}.
 */
final class SecureStore {

    private static final String ALIAS = "flipper_secure_v1";
    private static final String PREFIX = "enc:";
    private static final String TRANSFORM = "AES/GCM/NoPadding";

    private final SharedPreferences prefs;

    SecureStore(SharedPreferences prefs) {
        this.prefs = prefs;
    }

    boolean put(String name, String value) {
        if (value == null) {
            prefs.edit().remove(name).apply();
            return true;
        }
        try {
            Cipher cipher = Cipher.getInstance(TRANSFORM);
            cipher.init(Cipher.ENCRYPT_MODE, key());
            byte[] iv = cipher.getIV();
            byte[] data = cipher.doFinal(value.getBytes(StandardCharsets.UTF_8));
            String encoded = PREFIX
                    + Base64.encodeToString(iv, Base64.NO_WRAP)
                    + ":"
                    + Base64.encodeToString(data, Base64.NO_WRAP);
            prefs.edit().putString(name, encoded).apply();
            return true;
        } catch (Exception exc) {
            return false;
        }
    }

    String get(String name, String fallback) {
        String stored = prefs.getString(name, null);
        if (stored == null || stored.length() == 0) {
            return fallback;
        }
        if (!stored.startsWith(PREFIX)) {
            // Migrate a value written by an older build.
            if (put(name, stored)) {
                return stored;
            }
            return stored;
        }
        try {
            String body = stored.substring(PREFIX.length());
            int split = body.indexOf(':');
            if (split <= 0) {
                return fallback;
            }
            byte[] iv = Base64.decode(body.substring(0, split), Base64.NO_WRAP);
            byte[] data = Base64.decode(body.substring(split + 1), Base64.NO_WRAP);
            Cipher cipher = Cipher.getInstance(TRANSFORM);
            cipher.init(
                    Cipher.DECRYPT_MODE,
                    key(),
                    new GCMParameterSpec(128, iv)
            );
            return new String(cipher.doFinal(data), StandardCharsets.UTF_8);
        } catch (Exception exc) {
            return fallback;
        }
    }

    void remove(String name) {
        prefs.edit().remove(name).apply();
    }

    private SecretKey key() throws Exception {
        KeyStore store = KeyStore.getInstance("AndroidKeyStore");
        store.load(null);
        if (!store.containsAlias(ALIAS)) {
            KeyGenerator generator = KeyGenerator.getInstance(
                    KeyProperties.KEY_ALGORITHM_AES,
                    "AndroidKeyStore"
            );
            KeyGenParameterSpec spec = new KeyGenParameterSpec.Builder(
                    ALIAS,
                    KeyProperties.PURPOSE_ENCRYPT
                            | KeyProperties.PURPOSE_DECRYPT
            )
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(
                            KeyProperties.ENCRYPTION_PADDING_NONE
                    )
                    .setKeySize(256)
                    .build();
            generator.init(spec);
            generator.generateKey();
        }
        return (SecretKey) store.getKey(ALIAS, null);
    }
}
