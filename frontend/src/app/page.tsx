

"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import type { FormEvent } from "react";
import type { Session } from "@supabase/supabase-js";
import {
  Scribe,
  RealtimeEvents,
  CommitStrategy,
} from "@elevenlabs/client";
import type { RealtimeConnection } from "@elevenlabs/client";
import { supabase } from "@/lib/supabase";

type Message = {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
};

type StreamEvent = {
  type?: string;
  text?: string;
  error?: string;
  message?: string | { id?: string; content?: string };
  conversation_id?: string;
  id?: string;
  generated?: string;
};

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function ChatPage() {
  const [session, setSession] = useState<Session | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState("");
  const [authNotice, setAuthNotice] = useState("");

  const [messages, setMessages] = useState<Message[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "Hello. I am JOJO — an independent AI under active development. My core language model is trained from random initialization. Ask me anything, or explore the platform.",
    },
  ]);

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState<string | null>(null);

  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [liveMode, setLiveMode] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [voiceError, setVoiceError] = useState("");
  const [speakingId, setSpeakingId] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement>(null);
  const connectionRef = useRef<RealtimeConnection | null>(null);
  const liveModeRef = useRef(false);
  const loadingRef = useRef(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const transcriptLockRef = useRef(false);
  const mountedRef = useRef(true);

  const getAccessToken = useCallback(async () => {
    const {
      data: { session: currentSession },
      error,
    } = await supabase.auth.getSession();

    if (error) throw error;

    if (!currentSession?.access_token) {
      throw new Error("Your session expired. Please log in again.");
    }

    return currentSession.access_token;
  }, []);

  const stopSpeaking = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.src = "";
      audioRef.current = null;
    }

    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }

    setSpeakingId(null);
  }, []);

  const stopLiveSession = useCallback(() => {
    liveModeRef.current = false;
    setLiveMode(false);
    setIsListening(false);
    setLiveTranscript("");
    transcriptLockRef.current = false;

    const connection = connectionRef.current;
    connectionRef.current = null;

    if (connection) {
      connection.close();
    }
  }, []);

  const playElevenLabsSpeech = useCallback(
    async (text: string, messageId: string) => {
      if (!voiceEnabled) return;

      try {
        const token = await getAccessToken();

        const response = await fetch(`${API_URL}/api/v1/voice/speech`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${token}`,
          },
          body: JSON.stringify({ text }),
        });

        if (!response.ok) {
          throw new Error(`Voice service returned HTTP ${response.status}`);
        }

        const audioBlob = await response.blob();
        const audioUrl = URL.createObjectURL(audioBlob);

        if (!mountedRef.current) {
          URL.revokeObjectURL(audioUrl);
          return;
        }

        stopSpeaking();

        audioUrlRef.current = audioUrl;

        const audio = new Audio(audioUrl);
        audioRef.current = audio;

        audio.onplay = () => {
          setSpeakingId(messageId);
        };

        audio.onended = () => {
          if (audioRef.current === audio) {
            audioRef.current = null;
            setSpeakingId(null);

            if (audioUrlRef.current === audioUrl) {
              URL.revokeObjectURL(audioUrl);
              audioUrlRef.current = null;
            }

            if (liveModeRef.current) {
              void startLiveMicrophone();
            }
          }
        };

        audio.onerror = () => {
          if (audioRef.current === audio) {
            audioRef.current = null;
            setSpeakingId(null);
            setVoiceError("Could not play JOJO's voice response.");

            if (audioUrlRef.current === audioUrl) {
              URL.revokeObjectURL(audioUrl);
              audioUrlRef.current = null;
            }
          }
        };

        await audio.play();
      } catch (error) {
        setSpeakingId(null);
        setVoiceError(
          error instanceof Error
            ? error.message
            : "Could not generate JOJO voice."
        );
      }
    },
    [getAccessToken, stopSpeaking, voiceEnabled]
  );

  const sendMessage = useCallback(
    async (overrideText?: string) => {
      const content = (overrideText ?? input).trim();

      if (!content || loadingRef.current || !session) return;

      loadingRef.current = true;
      setLoading(true);
      setAuthError("");
      setVoiceError("");
      setLiveTranscript("");

      const userMsg: Message = {
        id: crypto.randomUUID(),
        role: "user",
        content,
      };

      const assistantId = crypto.randomUUID();

      const updatedMessages = [...messages, userMsg];

      setMessages([
        ...updatedMessages,
        {
          id: assistantId,
          role: "assistant",
          content: "",
        },
      ]);

      setInput("");

      try {
        const accessToken = await getAccessToken();

        const response = await fetch(`${API_URL}/api/v1/chat`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${accessToken}`,
            Accept: "text/event-stream",
          },
          body: JSON.stringify({
            messages: updatedMessages.map((message) => ({
              role: message.role,
              content: message.content,
            })),
            ...(conversationId
              ? { conversation_id: conversationId }
              : {}),
            stream: true,
          }),
        });

        if (!response.ok) {
          const errorData = await response.json().catch(() => null);
          throw new Error(
            errorData?.detail ||
              `Chat request failed: HTTP ${response.status}`
          );
        }

        if (!response.body) {
          throw new Error("The server did not provide a response stream.");
        }

        const contentType = response.headers.get("content-type") || "";

        if (!contentType.includes("text/event-stream")) {
          throw new Error(
            "The server did not return a streaming response. Check the backend deployment."
          );
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let buffer = "";
        let assistantText = "";
        let completed = false;

        const processEvent = (block: string) => {
          const dataLines = block
            .split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trimStart());

          if (dataLines.length === 0) return;

          const dataText = dataLines.join("\n");

          let event: StreamEvent;

          try {
            event = JSON.parse(dataText) as StreamEvent;
          } catch {
            throw new Error("JOJO received an invalid streaming event.");
          }

          if (event.type === "meta") {
            if (event.conversation_id) {
              setConversationId(event.conversation_id);
            }
            return;
          }

          if (event.type === "token") {
            if (typeof event.text === "string") {
              assistantText = event.text;

              setMessages((previous) =>
                previous.map((message) =>
                  message.id === assistantId
                    ? { ...message, content: assistantText }
                    : message
                )
              );
            }
            return;
          }

          if (event.type === "error") {
            const errorMessage =
              typeof event.error === "string"
                ? event.error
                : typeof event.message === "string"
                  ? event.message
                  : "The streaming response failed.";

            throw new Error(errorMessage);
          }

          if (event.type === "done") {
            completed = true;

            if (event.conversation_id) {
              setConversationId(event.conversation_id);
            }

            const finalMessage =
              typeof event.message === "object" && event.message !== null
                ? event.message
                : null;

            const finalContent =
              typeof finalMessage?.content === "string"
                ? finalMessage.content
                : typeof event.generated === "string"
                  ? event.generated
                  : assistantText;

            assistantText = finalContent || assistantText;

            setMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? { ...message, content: assistantText }
                  : message
              )
            );
          }
        };

        try {
          while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            buffer = buffer.replace(/\r\n/g, "\n");

            let separatorIndex = buffer.indexOf("\n\n");

            while (separatorIndex !== -1) {
              const block = buffer.slice(0, separatorIndex);
              buffer = buffer.slice(separatorIndex + 2);

              processEvent(block);

              separatorIndex = buffer.indexOf("\n\n");
            }
          }

          buffer += decoder.decode();
          buffer = buffer.replace(/\r\n/g, "\n");

          if (buffer.trim()) {
            processEvent(buffer);
          }
        } finally {
          reader.releaseLock();
        }

        if (!completed) {
          throw new Error(
            "JOJO's response stream ended before completion. Please try again."
          );
        }

        if (!assistantText.trim()) {
          throw new Error("JOJO completed the request without generating text.");
        }

        if (voiceEnabled) {
          await playElevenLabsSpeech(assistantText, assistantId);
        } else if (liveModeRef.current) {
          void startLiveMicrophone();
        }
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Unknown error";

        setMessages((previous) =>
          previous.map((item) =>
            item.id === assistantId
              ? {
                  ...item,
                  content: `JOJO connection error: ${message}`,
                }
              : item
          )
        );

        if (liveModeRef.current) {
          setVoiceError(message);
        }
      } finally {
        loadingRef.current = false;
        setLoading(false);
      }
    },
    [
      input,
      session,
      messages,
      conversationId,
      voiceEnabled,
      getAccessToken,
      playElevenLabsSpeech,
    ]
  );

  const startLiveMicrophone = useCallback(async () => {
    if (!liveModeRef.current || loadingRef.current) return;

    if (connectionRef.current) {
      connectionRef.current.close();
      connectionRef.current = null;
    }

    try {
      setVoiceError("");
      setLiveTranscript("");

      const accessToken = await getAccessToken();

      const tokenResponse = await fetch(
        `${API_URL}/api/v1/voice/token`,
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${accessToken}`,
          },
        }
      );

      if (!tokenResponse.ok) {
        throw new Error(
          `Could not start voice session: HTTP ${tokenResponse.status}`
        );
      }

      const tokenData = await tokenResponse.json();

      if (!liveModeRef.current) return;

      const connection = Scribe.connect({
        token: tokenData.token,
        modelId: "scribe_v3_live",
        commitStrategy: CommitStrategy.VAD,
        microphone: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      connectionRef.current = connection;

      connection.on(RealtimeEvents.OPEN, () => {
        if (liveModeRef.current) {
          setIsListening(true);
        }
      });

      connection.on(RealtimeEvents.PARTIAL_TRANSCRIPT, (event) => {
        if (liveModeRef.current) {
          setLiveTranscript(event.text || "");
        }
      });

      connection.on(RealtimeEvents.COMMITTED_TRANSCRIPT, (event) => {
        const transcript = event.text?.trim();

        if (
          !transcript ||
          !liveModeRef.current ||
          transcriptLockRef.current
        ) {
          return;
        }

        transcriptLockRef.current = true;
        setLiveTranscript("");

        const currentConnection = connectionRef.current;
        connectionRef.current = null;

        if (currentConnection) {
          currentConnection.close();
        }

        setIsListening(false);

        void sendMessage(transcript).finally(() => {
          transcriptLockRef.current = false;
        });
      });

      connection.on(RealtimeEvents.ERROR, () => {
        setVoiceError("Live transcription encountered an error.");
      });

      connection.on(RealtimeEvents.AUTH_ERROR, () => {
        setVoiceError("ElevenLabs voice authentication failed.");
      });

      connection.on(RealtimeEvents.CLOSE, () => {
        if (connectionRef.current === connection) {
          connectionRef.current = null;
          setIsListening(false);
        }
      });
    } catch (error) {
      setIsListening(false);
      setVoiceError(
        error instanceof Error
          ? error.message
          : "Could not start live microphone."
      );
    }
  }, [getAccessToken, sendMessage]);

  const startLiveSession = useCallback(async () => {
    if (!session) return;

    stopSpeaking();
    setVoiceError("");
    liveModeRef.current = true;
    setLiveMode(true);

    await startLiveMicrophone();
  }, [session, startLiveMicrophone, stopSpeaking]);

  function toggleLiveSession() {
    if (liveModeRef.current) {
      stopLiveSession();
      stopSpeaking();
    } else {
      void startLiveSession();
    }
  }

  useEffect(() => {
    mountedRef.current = true;
    let active = true;

    async function loadSession() {
      const { data, error } = await supabase.auth.getSession();

      if (!active) return;

      if (error) {
        setAuthError(error.message);
      }

      setSession(data.session);
      setAuthLoading(false);
    }

    void loadSession();

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, newSession) => {
      if (active) {
        setSession(newSession);
      }
    });

    return () => {
      active = false;
      mountedRef.current = false;
      subscription.unsubscribe();

      liveModeRef.current = false;

      connectionRef.current?.close();
      connectionRef.current = null;

      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current.src = "";
        audioRef.current = null;
      }

      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, liveTranscript]);

  async function handleAuth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    setAuthError("");
    setAuthNotice("");
    setAuthSubmitting(true);

    try {
      if (authMode === "signup") {
        const { data, error } = await supabase.auth.signUp({
          email: email.trim(),
          password,
        });

        if (error) throw error;

        if (!data.session) {
          setAuthNotice(
            "Account created. Check your email to confirm your account, then log in."
          );
        } else {
          setAuthNotice("Account created successfully.");
        }
      } else {
        const { error } = await supabase.auth.signInWithPassword({
          email: email.trim(),
          password,
        });

        if (error) throw error;

        setAuthNotice("Successfully logged in.");
        setConversationId(null);
        setMessages([
          {
            id: "welcome",
            role: "assistant",
            content: "Hello! I'm JOJO. How can I help you today?",
          },
        ]);
      }
    } catch (error) {
      setAuthError(
        error instanceof Error ? error.message : "Authentication failed."
      );
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleLogout() {
    setAuthError("");
    stopLiveSession();
    stopSpeaking();

    const { error } = await supabase.auth.signOut();

    if (error) {
      setAuthError(error.message);
      return;
    }

    setConversationId(null);
    setInput("");
    setMessages([
      {
        id: "welcome",
        role: "assistant",
        content:
          "Hello. I am JOJO — an independent AI under active development.",
      },
    ]);
  }

  if (authLoading) {
    return (
      <main className="min-h-screen flex items-center justify-center bg-gray-950 text-gray-300">
        Checking your JOJO session...
      </main>
    );
  }

  if (!session) {
    return (
      <main className="min-h-screen flex items-center justify-center bg-gray-950 px-4 py-10">
        <div className="w-full max-w-md rounded-2xl border border-gray-800 bg-gray-900 p-8 shadow-xl">
          <div className="mb-8 text-center">
            <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-jojo-500 to-jojo-700 text-xl font-bold text-white">
              J
            </div>

            <h1 className="text-2xl font-bold text-white">JOJO AI</h1>

            <p className="mt-2 text-sm text-gray-400">
              Your independent conversational AI
            </p>
          </div>

          <div className="mb-6 grid grid-cols-2 gap-2 rounded-xl bg-gray-950 p-1">
            <button
              type="button"
              onClick={() => {
                setAuthMode("login");
                setAuthError("");
                setAuthNotice("");
              }}
              className={`rounded-lg py-2 text-sm font-medium ${
                authMode === "login"
                  ? "bg-jojo-600 text-white"
                  : "text-gray-400 hover:text-white"
              }`}
            >
              Log in
            </button>

            <button
              type="button"
              onClick={() => {
                setAuthMode("signup");
                setAuthError("");
                setAuthNotice("");
              }}
              className={`rounded-lg py-2 text-sm font-medium ${
                authMode === "signup"
                  ? "bg-jojo-600 text-white"
                  : "text-gray-400 hover:text-white"
              }`}
            >
              Create account
            </button>
          </div>

          <form onSubmit={handleAuth} className="space-y-4">
            <div>
              <label className="mb-2 block text-sm text-gray-300">
                Email address
              </label>

              <input
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                placeholder="you@example.com"
                className="w-full rounded-xl border border-gray-700 bg-gray-950 px-4 py-3 text-sm text-white outline-none focus:ring-2 focus:ring-jojo-500"
              />
            </div>

            <div>
              <label className="mb-2 block text-sm text-gray-300">
                Password
              </label>

              <input
                type="password"
                required
                minLength={6}
                autoComplete={
                  authMode === "login" ? "current-password" : "new-password"
                }
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder="At least 6 characters"
                className="w-full rounded-xl border border-gray-700 bg-gray-950 px-4 py-3 text-sm text-white outline-none focus:ring-2 focus:ring-jojo-500"
              />
            </div>

            {authError && (
              <p className="rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-300">
                {authError}
              </p>
            )}

            {authNotice && (
              <p className="rounded-lg border border-green-900 bg-green-950/40 p-3 text-sm text-green-300">
                {authNotice}
              </p>
            )}

            <button
              type="submit"
              disabled={authSubmitting}
              className="w-full rounded-xl bg-jojo-600 px-4 py-3 text-sm font-semibold text-white transition hover:bg-jojo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {authSubmitting
                ? "Please wait..."
                : authMode === "login"
                  ? "Log in to JOJO"
                  : "Create my account"}
            </button>
          </form>

          <p className="mt-6 text-center text-xs text-gray-500">
            Secure authentication powered by Supabase.
          </p>
        </div>
      </main>
    );
  }

  return (
    <div className="mx-auto flex h-screen max-w-4xl flex-col bg-gray-950 text-gray-100">
      <header className="flex items-center justify-between border-b border-gray-800 px-6 py-4">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-jojo-500 to-jojo-700 text-sm font-bold text-white">
            J
          </div>

          <div>
            <h1 className="text-lg font-semibold tracking-tight">JOJO AI</h1>
            <p className="text-xs text-gray-500">Independent · Experimental</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <span className="hidden max-w-40 truncate text-xs text-gray-400 sm:block">
            {session.user.email}
          </span>

          <span className="rounded-full bg-gray-800 px-2 py-1 text-xs text-gray-400">
            jojo-mini
          </span>

          <button
            onClick={handleLogout}
            className="rounded-lg border border-gray-700 px-3 py-2 text-xs text-gray-300 hover:bg-gray-800"
          >
            Log out
          </button>
        </div>
      </header>

      <main className="flex-1 space-y-4 overflow-y-auto px-4 py-6">
        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex ${
              message.role === "user" ? "justify-end" : "justify-start"
            }`}
          >
            <div
              className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                message.role === "user"
                  ? "bg-jojo-600 text-white"
                  : "border border-gray-800 bg-gray-900 text-gray-200"
              }`}
            >
              <div>{message.content}</div>

              {message.role === "assistant" && message.id !== "welcome" && (
                <div className="mt-3 flex items-center gap-3 border-t border-gray-700 pt-2">
                  <button
                    type="button"
                    onClick={() =>
                      speakingId === message.id
                        ? stopSpeaking()
                        : void playElevenLabsSpeech(
                            message.content,
                            message.id
                          )
                    }
                    className="text-xs text-gray-400 hover:text-white"
                    title="Play response"
                  >
                    {speakingId === message.id ? "Stop" : "Listen"}
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}

        {liveTranscript && (
          <div className="flex justify-end">
            <div className="max-w-[80%] rounded-2xl border border-jojo-600/50 bg-jojo-600/10 px-4 py-3 text-sm text-jojo-200">
              <p className="mb-1 text-xs text-jojo-400">Hearing you...</p>
              {liveTranscript}
            </div>
          </div>
        )}

        {loading && (
          <div className="flex justify-start">
            <div className="rounded-2xl border border-gray-800 bg-gray-900 px-4 py-3 text-sm text-gray-400">
              JOJO is thinking...
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </main>

      <footer className="border-t border-gray-800 px-4 py-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => {
                if (voiceEnabled) {
                  stopSpeaking();
                }
                setVoiceEnabled((previous) => !previous);
              }}
              className={`rounded-lg border px-3 py-2 text-xs ${
                voiceEnabled
                  ? "border-jojo-600 bg-jojo-600/20 text-jojo-300"
                  : "border-gray-700 text-gray-400"
              }`}
            >
              {voiceEnabled ? "AI voice ON" : "AI voice OFF"}
            </button>

            {speakingId && (
              <button
                type="button"
                onClick={() => {
                  stopSpeaking();
                  if (liveModeRef.current) {
                    void startLiveMicrophone();
                  }
                }}
                className="text-xs text-red-400 hover:text-red-300"
              >
                Interrupt voice
              </button>
            )}
          </div>

          <span
            className={`text-xs ${
              isListening
                ? "animate-pulse text-red-400"
                : liveMode
                  ? "text-jojo-300"
                  : "text-gray-500"
            }`}
          >
            {isListening
              ? "Listening..."
              : liveMode
                ? "Live conversation active"
                : "Live conversation off"}
          </span>
        </div>

        <div className="mb-3">
          <button
            type="button"
            onClick={toggleLiveSession}
            disabled={loading && !liveMode}
            className={`w-full rounded-xl border px-4 py-3 text-sm font-semibold transition ${
              liveMode
                ? "border-red-500 bg-red-600 text-white hover:bg-red-500"
                : "border-jojo-600 bg-jojo-600/20 text-jojo-300 hover:bg-jojo-600/40"
            } disabled:cursor-not-allowed disabled:opacity-50`}
          >
            {liveMode
              ? "End live conversation"
              : "Start live conversation"}
          </button>
        </div>

        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) =>
              event.key === "Enter" &&
              !event.shiftKey &&
              void sendMessage()
            }
            placeholder="Message JOJO..."
            className="min-w-0 flex-1 rounded-xl border border-gray-700 bg-gray-900 px-4 py-3 text-sm outline-none focus:ring-2 focus:ring-jojo-500 placeholder:text-gray-600"
            disabled={loading}
          />

          <button
            onClick={() => void sendMessage()}
            disabled={loading || !input.trim()}
            className="rounded-xl bg-jojo-600 px-5 py-3 text-sm font-medium text-white transition hover:bg-jojo-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Send
          </button>
        </div>

        {voiceError && (
          <p className="mt-2 text-center text-xs text-red-400">
            {voiceError}
          </p>
        )}

        <p className="mt-2 text-center text-xs text-gray-600">
          Live voice: ElevenLabs Scribe transcription and ElevenLabs speech.
          JOJO generates the responses. Microphone access requires permission.
        </p>
      </footer>
    </div>
  );
}
