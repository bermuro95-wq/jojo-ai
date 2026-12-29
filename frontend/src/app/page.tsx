"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import Image from "next/image";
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

type Conversation = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
};

type ConversationMessage = {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  created_at: string;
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

type AuthMode = "login" | "signup" | "forgot" | "reset";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8010";

const WELCOME_MESSAGE =
  "Welcome to JOJO. I'm here to help you explore ideas, solve problems, learn new things, and get work done. What would you like to work on today?";

export default function ChatPage() {
  const [session, setSession] = useState<Session | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const [authPanelOpen, setAuthPanelOpen] = useState(false);

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");

  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);

  const [authError, setAuthError] = useState("");
  const [authNotice, setAuthNotice] = useState("");

  const [messages, setMessages] = useState<Message[]>([
    {
      id: "welcome",
      role: "assistant",
      content: WELCOME_MESSAGE,
    },
  ]);

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");

  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [liveMode, setLiveMode] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [voiceError, setVoiceError] = useState("");
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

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
      throw new Error("Your session has expired. Please sign in again.");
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

    if (connection) connection.close();
  }, []);

  const refreshConversations = useCallback(async () => {
    if (!session) {
      setConversations([]);
      return;
    }

    try {
      const token = await getAccessToken();

      const response = await fetch(`${API_URL}/api/v1/conversations`, {
        method: "GET",
        headers: { Authorization: `Bearer ${token}` },
        cache: "no-store",
      });

      if (!response.ok) {
        throw new Error(
          `Unable to load chat history (HTTP ${response.status}).`
        );
      }

      const data = (await response.json()) as Conversation[];

      setConversations(Array.isArray(data) ? data : []);
      setHistoryError("");
    } catch (error) {
      setHistoryError(
        error instanceof Error
          ? error.message
          : "Unable to load chat history."
      );
    }
  }, [getAccessToken, session]);

  const openConversation = useCallback(
    async (id: string) => {
      if (!session || loadingRef.current) return;

      setHistoryLoading(true);
      setHistoryError("");

      stopSpeaking();
      stopLiveSession();

      try {
        const token = await getAccessToken();

        const response = await fetch(
          `${API_URL}/api/v1/conversations/${encodeURIComponent(id)}/messages`,
          {
            method: "GET",
            headers: { Authorization: `Bearer ${token}` },
            cache: "no-store",
          }
        );

        if (!response.ok) {
          throw new Error(
            `Unable to open conversation (HTTP ${response.status}).`
          );
        }

        const rows = (await response.json()) as ConversationMessage[];

        const restored: Message[] = (Array.isArray(rows) ? rows : [])
          .filter(
            (row) =>
              row.role === "user" ||
              row.role === "assistant" ||
              row.role === "system"
          )
          .map((row) => ({
            id: row.id,
            role: row.role,
            content: row.content,
          }));

        setConversationId(id);

        setMessages(
          restored.length
            ? restored
            : [
                {
                  id: "welcome",
                  role: "assistant",
                  content: WELCOME_MESSAGE,
                },
              ]
        );

        setInput("");
        setVoiceError("");
        setSidebarOpen(false);
      } catch (error) {
        setHistoryError(
          error instanceof Error
            ? error.message
            : "Unable to open conversation."
        );
      } finally {
        setHistoryLoading(false);
      }
    },
    [getAccessToken, session, stopLiveSession, stopSpeaking]
  );

  const deleteConversation = useCallback(
    async (id: string) => {
      if (!session || loadingRef.current) return;

      if (
        !window.confirm(
          "Delete this conversation? This cannot be undone."
        )
      ) {
        return;
      }

      setHistoryError("");

      try {
        const token = await getAccessToken();

        const response = await fetch(
          `${API_URL}/api/v1/conversations/${encodeURIComponent(id)}`,
          {
            method: "DELETE",
            headers: { Authorization: `Bearer ${token}` },
          }
        );

        if (!response.ok && response.status !== 204) {
          throw new Error(
            `Unable to delete conversation (HTTP ${response.status}).`
          );
        }

        if (conversationId === id) {
          setConversationId(null);
          setMessages([
            {
              id: "welcome",
              role: "assistant",
              content: WELCOME_MESSAGE,
            },
          ]);
          setInput("");
        }

        await refreshConversations();
      } catch (error) {
        setHistoryError(
          error instanceof Error
            ? error.message
            : "Unable to delete conversation."
        );
      }
    },
    [conversationId, getAccessToken, refreshConversations, session]
  );

  useEffect(() => {
    if (session) {
      void refreshConversations();
    } else {
      setConversations([]);
      setHistoryError("");
    }
  }, [session, refreshConversations]);

  const startLiveMicrophone = useCallback(async () => {
    if (!session || !liveModeRef.current || loadingRef.current) return;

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
          `Unable to start voice session (HTTP ${tokenResponse.status}).`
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
        if (liveModeRef.current) setIsListening(true);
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
        currentConnection?.close();

        setIsListening(false);

        void sendMessage(transcript).finally(() => {
          transcriptLockRef.current = false;
        });
      });

      connection.on(RealtimeEvents.ERROR, () => {
        setVoiceError("Voice transcription encountered an error.");
      });

      connection.on(RealtimeEvents.AUTH_ERROR, () => {
        setVoiceError("Voice authentication failed. Please try again.");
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
          : "Unable to access the microphone."
      );
    }
  }, [getAccessToken, session]);

  const playElevenLabsSpeech = useCallback(
    async (text: string, messageId: string) => {
      if (!session || !voiceEnabled || !text.trim()) return;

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
          throw new Error(
            `Voice service returned HTTP ${response.status}.`
          );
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

        audio.onplay = () => setSpeakingId(messageId);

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
            setVoiceError("Unable to play the voice response.");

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
            : "Unable to generate voice response."
        );
      }
    },
    [
      getAccessToken,
      session,
      startLiveMicrophone,
      stopSpeaking,
      voiceEnabled,
    ]
  );

  const sendMessage = useCallback(
    async (overrideText?: string) => {
      const content = (overrideText ?? input).trim();

      if (!content || loadingRef.current) return;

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
        // Guests send no authentication token.
        // Signed-in users send their Supabase access token.
        const accessToken = session ? await getAccessToken() : null;

        const headers: Record<string, string> = {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        };

        if (accessToken) {
          headers.Authorization = `Bearer ${accessToken}`;
        }

        const response = await fetch(`${API_URL}/api/v1/chat`, {
          method: "POST",
          headers,
          body: JSON.stringify({
            messages: updatedMessages.map((message) => ({
              role: message.role,
              content: message.content,
            })),
            ...(session && conversationId
              ? { conversation_id: conversationId }
              : {}),
            stream: true,
          }),
        });

        if (!response.ok) {
          const errorData = await response.json().catch(() => null);

          throw new Error(
            errorData?.detail ||
              `Chat request failed (HTTP ${response.status}).`
          );
        }

        if (!response.body) {
          throw new Error("The server did not provide a response stream.");
        }

        const contentType = response.headers.get("content-type") || "";

        if (!contentType.includes("text/event-stream")) {
          throw new Error("The server returned an invalid response format.");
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

          if (!dataLines.length) return;

          let event: StreamEvent;

          try {
            event = JSON.parse(dataLines.join("\n")) as StreamEvent;
          } catch {
            throw new Error("JOJO received an invalid response event.");
          }

          if (event.type === "meta") {
            // Only authenticated chats should receive a saved conversation ID.
            if (session && event.conversation_id) {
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
            throw new Error(
              event.error ||
                event.message?.toString() ||
                "The response could not be generated."
            );
          }

          if (event.type === "done") {
            completed = true;

            if (session && event.conversation_id) {
              setConversationId(event.conversation_id);
            }

            const finalMessage =
              typeof event.message === "object" &&
              event.message !== null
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
              processEvent(buffer.slice(0, separatorIndex));
              buffer = buffer.slice(separatorIndex + 2);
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
            "The response ended before completion. Please retry."
          );
        }

        if (!assistantText.trim()) {
          throw new Error("JOJO returned an empty response.");
        }

        // Voice generation is available only to signed-in users.
        if (voiceEnabled && session) {
          await playElevenLabsSpeech(assistantText, assistantId);
        } else if (liveModeRef.current && session) {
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
                  content: `I couldn't complete that request. ${message}`,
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

        // This clears guest history locally and refreshes saved history
        // for authenticated users.
        void refreshConversations();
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
      startLiveMicrophone,
      refreshConversations,
    ]
  );

  const startLiveSession = useCallback(async () => {
    if (!session) {
      setAuthNotice("Sign in to use JOJO voice features.");
      setAuthMode("login");
      setAuthPanelOpen(true);
      return;
    }

    stopSpeaking();
    setVoiceError("");
    liveModeRef.current = true;
    setLiveMode(true);

    await startLiveMicrophone();
  }, [session, startLiveMicrophone, stopSpeaking]);

  function stopLiveSessionAndVoice() {
    stopLiveSession();
    stopSpeaking();
  }

  function toggleLiveSession() {
    if (liveModeRef.current) {
      stopLiveSessionAndVoice();
    } else {
      void startLiveSession();
    }
  }

  function startNewChat() {
    stopSpeaking();
    stopLiveSession();

    setConversationId(null);

    setMessages([
      {
        id: "welcome",
        role: "assistant",
        content: WELCOME_MESSAGE,
      },
    ]);

    setInput("");
    setVoiceError("");
    setSidebarOpen(false);
  }

  function openAuth(mode: AuthMode = "login") {
    setAuthMode(mode);
    setAuthPanelOpen(true);
    setAuthError("");
    setAuthNotice("");
    setPassword("");
    setConfirmPassword("");
    setShowPassword(false);
    setShowConfirmPassword(false);
    setSidebarOpen(false);
  }

  function continueAsGuest() {
    setAuthPanelOpen(false);
    setAuthMode("login");
    setAuthError("");
    setAuthNotice("");
    setPassword("");
    setConfirmPassword("");
  }

  async function copyMessage(message: Message) {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedId(message.id);
      window.setTimeout(() => setCopiedId(null), 1800);
    } catch {
      setVoiceError("Unable to copy this response.");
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
    } = supabase.auth.onAuthStateChange((event, newSession) => {
      if (!active) return;

      setSession(newSession);

      if (event === "PASSWORD_RECOVERY") {
        setAuthMode("reset");
        setAuthPanelOpen(true);
        setAuthError("");
        setAuthNotice(
          "Choose a new password for your JOJO account."
        );
        setPassword("");
        setConfirmPassword("");
      } else if (event === "SIGNED_IN") {
        setAuthPanelOpen(false);
        setAuthError("");
      } else if (event === "SIGNED_OUT") {
        setAuthPanelOpen(false);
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
            "Your account has been created. Check your email to verify your address before signing in."
          );
        } else {
          setAuthNotice("Your account is ready.");
          setAuthPanelOpen(false);
          setConversationId(null);
          setMessages([
            {
              id: "welcome",
              role: "assistant",
              content: WELCOME_MESSAGE,
            },
          ]);
        }
      } else {
        const { error } = await supabase.auth.signInWithPassword({
          email: email.trim(),
          password,
        });

        if (error) throw error;

        setAuthNotice("You are signed in.");
        setAuthPanelOpen(false);
        setConversationId(null);
        setMessages([
          {
            id: "welcome",
            role: "assistant",
            content: WELCOME_MESSAGE,
          },
        ]);
      }
    } catch (error) {
      setAuthError(
        error instanceof Error
          ? error.message
          : "Authentication failed."
      );
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleForgotPassword(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    setAuthError("");
    setAuthNotice("");
    setAuthSubmitting(true);

    try {
      const { error } = await supabase.auth.resetPasswordForEmail(
        email.trim(),
        {
          redirectTo: `${window.location.origin}/`,
        }
      );

      if (error) throw error;

      setAuthNotice(
        "If an account exists for this email, a password recovery link will be sent. Check your inbox."
      );
    } catch (error) {
      setAuthError(
        error instanceof Error
          ? error.message
          : "Unable to request a password reset."
      );
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handlePasswordReset(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    setAuthError("");
    setAuthNotice("");

    if (password.length < 6) {
      setAuthError("Your new password must contain at least 6 characters.");
      return;
    }

    if (password !== confirmPassword) {
      setAuthError("Your passwords do not match.");
      return;
    }

    setAuthSubmitting(true);

    try {
      const { error } = await supabase.auth.updateUser({
        password,
      });

      if (error) throw error;

      setPassword("");
      setConfirmPassword("");
      setAuthNotice("Your password has been updated successfully.");

      setAuthMode("login");
      setAuthPanelOpen(false);
    } catch (error) {
      setAuthError(
        error instanceof Error
          ? error.message
          : "Unable to update your password."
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
    setConversations([]);
    setInput("");

    setMessages([
      {
        id: "welcome",
        role: "assistant",
        content: WELCOME_MESSAGE,
      },
    ]);

    setAuthPanelOpen(false);
  }

  if (authLoading) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-[#101014] text-sm text-zinc-400">
        <div className="flex items-center gap-3">
          <div className="h-7 w-7 animate-pulse rounded-xl bg-violet-600" />
          Preparing your workspace...
        </div>
      </main>
    );
  }

  // Authentication screen is shown only when a guest chooses to sign in,
  // create an account, recover a password, or reset a password.
  if (authPanelOpen && (!session || authMode === "reset")) {
    const isLogin = authMode === "login";
    const isSignup = authMode === "signup";
    const isForgot = authMode === "forgot";
    const isReset = authMode === "reset";

    const formTitle = isLogin
      ? "Welcome back"
      : isSignup
        ? "Create your account"
        : isForgot
          ? "Forgot your password?"
          : "Choose a new password";

    const formDescription = isLogin
      ? "Sign in to save your conversations and access your account."
      : isSignup
        ? "Create a JOJO account to keep your conversations."
        : isForgot
          ? "Enter your email address and we'll send you a recovery link."
          : "Enter and confirm your new password.";

    return (
      <main className="flex min-h-screen items-center justify-center bg-[#101014] px-5 py-10 text-zinc-100">
        <div className="w-full max-w-md">
          <div className="mb-10 text-center">
           <div className="mx-auto mb-5 relative h-20 w-20 overflow-hidden rounded-2xl shadow-xl shadow-violet-950/40">
  <Image
    src="/jojo-logo.png"
    alt="JOJO AI logo"
    fill
    priority
    sizes="80px"
    className="object-contain"
  />
</div>

            <h1 className="text-3xl font-semibold tracking-tight">
              JOJO
            </h1>

            <p className="mt-2 text-sm text-zinc-400">
              Your intelligent AI assistant
            </p>
          </div>

          <div className="rounded-3xl border border-white/10 bg-[#19191f] p-7 shadow-2xl sm:p-9">
            <div className="mb-7">
              <h2 className="text-xl font-semibold">{formTitle}</h2>
              <p className="mt-2 text-sm leading-6 text-zinc-400">
                {formDescription}
              </p>
            </div>

            {(isLogin || isSignup) && (
              <div className="mb-6 grid grid-cols-2 rounded-xl bg-[#101014] p-1">
                <button
                  type="button"
                  onClick={() => openAuth("login")}
                  className={`rounded-lg py-2.5 text-sm font-medium transition ${
                    isLogin
                      ? "bg-[#303039] text-white"
                      : "text-zinc-400 hover:text-white"
                  }`}
                >
                  Sign in
                </button>

                <button
                  type="button"
                  onClick={() => openAuth("signup")}
                  className={`rounded-lg py-2.5 text-sm font-medium transition ${
                    isSignup
                      ? "bg-[#303039] text-white"
                      : "text-zinc-400 hover:text-white"
                  }`}
                >
                  Create account
                </button>
              </div>
            )}

            <form
              onSubmit={
                isForgot
                  ? handleForgotPassword
                  : isReset
                    ? handlePasswordReset
                    : handleAuth
              }
              className="space-y-5"
            >
              {!isReset && (
                <div>
                  <label className="mb-2 block text-sm font-medium text-zinc-300">
                    Email address
                  </label>

                  <input
                    type="email"
                    required
                    autoComplete="email"
                    value={email}
                    onChange={(event) => setEmail(event.target.value)}
                    placeholder="name@example.com"
                    className="w-full rounded-xl border border-white/10 bg-[#101014] px-4 py-3.5 text-sm text-white outline-none transition placeholder:text-zinc-600 focus:border-violet-500 focus:ring-2 focus:ring-violet-500/20"
                  />
                </div>
              )}

              {!isForgot && (
                <div>
                  <label className="mb-2 block text-sm font-medium text-zinc-300">
                    {isReset ? "New password" : "Password"}
                  </label>

                  <div className="relative">
                    <input
                      type={showPassword ? "text" : "password"}
                      required
                      minLength={6}
                      autoComplete={
                        isLogin
                          ? "current-password"
                          : "new-password"
                      }
                      value={password}
                      onChange={(event) =>
                        setPassword(event.target.value)
                      }
                      placeholder={
                        isReset
                          ? "Enter your new password"
                          : "Enter your password"
                      }
                      className="w-full rounded-xl border border-white/10 bg-[#101014] px-4 py-3.5 pr-20 text-sm text-white outline-none transition placeholder:text-zinc-600 focus:border-violet-500 focus:ring-2 focus:ring-violet-500/20"
                    />

                    <button
                      type="button"
                      onClick={() =>
                        setShowPassword((previous) => !previous)
                      }
                      className="absolute inset-y-0 right-3 text-xs font-medium text-violet-300 hover:text-violet-200"
                    >
                      {showPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>
              )}

              {isReset && (
                <div>
                  <label className="mb-2 block text-sm font-medium text-zinc-300">
                    Confirm new password
                  </label>

                  <div className="relative">
                    <input
                      type={
                        showConfirmPassword ? "text" : "password"
                      }
                      required
                      minLength={6}
                      autoComplete="new-password"
                      value={confirmPassword}
                      onChange={(event) =>
                        setConfirmPassword(event.target.value)
                      }
                      placeholder="Confirm your new password"
                      className="w-full rounded-xl border border-white/10 bg-[#101014] px-4 py-3.5 pr-20 text-sm text-white outline-none transition placeholder:text-zinc-600 focus:border-violet-500 focus:ring-2 focus:ring-violet-500/20"
                    />

                    <button
                      type="button"
                      onClick={() =>
                        setShowConfirmPassword((previous) => !previous)
                      }
                      className="absolute inset-y-0 right-3 text-xs font-medium text-violet-300 hover:text-violet-200"
                    >
                      {showConfirmPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>
              )}

              {isLogin && (
                <div className="-mt-2 flex justify-end">
                  <button
                    type="button"
                    onClick={() => openAuth("forgot")}
                    className="text-xs font-medium text-violet-300 transition hover:text-violet-200"
                  >
                    Forgot password?
                  </button>
                </div>
              )}

              {authError && (
                <p
                  role="alert"
                  className="rounded-xl border border-red-500/20 bg-red-500/10 p-3 text-sm text-red-300"
                >
                  {authError}
                </p>
              )}

              {authNotice && (
                <p
                  role="status"
                  className="rounded-xl border border-emerald-500/20 bg-emerald-500/10 p-3 text-sm leading-6 text-emerald-300"
                >
                  {authNotice}
                </p>
              )}

              <button
                type="submit"
                disabled={authSubmitting}
                className="w-full rounded-xl bg-violet-600 px-4 py-3.5 text-sm font-semibold text-white transition hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {authSubmitting
                  ? "Please wait..."
                  : isLogin
                    ? "Sign in to JOJO"
                    : isSignup
                      ? "Create account"
                      : isForgot
                        ? "Send recovery email"
                        : "Update password"}
              </button>
            </form>

            {(isForgot || isReset) && (
              <button
                type="button"
                onClick={() => openAuth("login")}
                className="mt-5 w-full text-center text-sm text-violet-300 transition hover:text-violet-200"
              >
                Back to sign in
              </button>
            )}

            <div className="mt-7 border-t border-white/[0.07] pt-5">
              <button
                type="button"
                onClick={continueAsGuest}
                className="w-full rounded-xl border border-white/10 px-4 py-3 text-sm font-medium text-zinc-300 transition hover:bg-white/5 hover:text-white"
              >
                Continue as guest
              </button>

              <p className="mt-4 text-center text-xs leading-5 text-zinc-500">
                Guest chats are temporary. Sign in to save your
                conversations.
              </p>
            </div>
          </div>
        </div>
      </main>
    );
  }

  const hasConversation = messages.some(
    (message) => message.role === "user"
  );

  return (
    <div className="flex h-[100dvh] overflow-hidden bg-[#101014] text-zinc-100">
      {sidebarOpen && (
        <button
          aria-label="Close navigation"
          onClick={() => setSidebarOpen(false)}
          className="fixed inset-0 z-30 bg-black/60 md:hidden"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[270px] flex-col border-r border-white/[0.07] bg-[#17171c] transition-transform duration-200 md:static md:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-[68px] items-center justify-between px-5">
          <div className="flex items-center gap-3">
            <div className="relative h-10 w-10 shrink-0 overflow-hidden rounded-xl">
  <Image
    src="/jojo-logo.png"
    alt="JOJO AI logo"
    fill
    sizes="40px"
    className="object-contain"
  />
</div>

            <span className="text-lg font-semibold tracking-tight">
              JOJO
            </span>
          </div>

          <button
            onClick={() => setSidebarOpen(false)}
            className="rounded-lg p-2 text-zinc-400 hover:bg-white/5 md:hidden"
            aria-label="Close sidebar"
          >
            ×
          </button>
        </div>

        <div className="px-3 pb-4 pt-3">
          <button
            onClick={startNewChat}
            className="flex w-full items-center gap-3 rounded-xl border border-white/10 bg-white/[0.04] px-4 py-3 text-sm font-medium text-zinc-200 transition hover:bg-white/[0.08]"
          >
            <span className="text-lg">＋</span>
            New chat
          </button>
        </div>

        <div className="flex items-center justify-between px-5 pb-3 pt-2">
          <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-500">
            {session ? "Your conversations" : "Guest session"}
          </span>

          {session && (
            <button
              type="button"
              onClick={() => void refreshConversations()}
              disabled={historyLoading}
              className="text-xs text-zinc-500 transition hover:text-zinc-200 disabled:opacity-50"
              aria-label="Refresh conversation history"
            >
              Refresh
            </button>
          )}
        </div>

        {historyError && (
          <p className="mx-3 mb-2 rounded-lg border border-red-500/20 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {historyError}
          </p>
        )}

        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
          {session && historyLoading && (
            <p className="px-3 py-2 text-xs text-zinc-500">
              Loading conversation...
            </p>
          )}

          {!session && (
            <div className="mx-2 rounded-xl border border-white/[0.07] bg-white/[0.03] p-3">
              <p className="text-xs leading-5 text-zinc-400">
                You're chatting as a guest. Your conversations won't
                be saved.
              </p>

              <button
                type="button"
                onClick={() => openAuth("signup")}
                className="mt-3 text-xs font-semibold text-violet-300 hover:text-violet-200"
              >
                Create an account →
              </button>
            </div>
          )}

          {session && !historyLoading && conversations.length === 0 && (
            <p className="px-3 py-2 text-xs leading-5 text-zinc-500">
              Your saved conversations will appear here.
            </p>
          )}

          <div className="space-y-1">
            {conversations.map((conversation) => (
              <div
                key={conversation.id}
                className={`group flex items-center gap-1 rounded-xl transition ${
                  conversationId === conversation.id
                    ? "bg-violet-500/10 text-violet-200"
                    : "text-zinc-300 hover:bg-white/[0.05]"
                }`}
              >
                <button
                  type="button"
                  onClick={() => void openConversation(conversation.id)}
                  disabled={loading || historyLoading}
                  title={conversation.title}
                  className="min-w-0 flex-1 truncate px-3 py-2.5 text-left text-sm disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <span className="mr-2 text-zinc-500">◈</span>
                  {conversation.title || "New conversation"}
                </button>

                <button
                  type="button"
                  onClick={() =>
                    void deleteConversation(conversation.id)
                  }
                  disabled={loading || historyLoading}
                  aria-label={`Delete ${
                    conversation.title || "conversation"
                  }`}
                  title="Delete conversation"
                  className="mr-1 rounded-lg px-2 py-1.5 text-xs text-zinc-500 opacity-100 transition hover:bg-red-500/10 hover:text-red-300 sm:opacity-0 sm:group-hover:opacity-100 disabled:cursor-not-allowed disabled:opacity-30"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-auto border-t border-white/[0.07] p-3">
          <div className="mb-3 flex items-center gap-3 rounded-xl px-3 py-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-zinc-700 text-sm font-semibold">
              {(session?.user.email || "G").charAt(0).toUpperCase()}
            </div>

            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium text-zinc-200">
                {session?.user.email || "Guest"}
              </p>

              <p className="mt-0.5 text-xs text-zinc-500">
                {session ? "JOJO account" : "Guest mode · Not saved"}
              </p>
            </div>
          </div>

          {session ? (
            <button
              onClick={() => void handleLogout()}
              className="w-full rounded-xl px-3 py-2.5 text-left text-sm text-zinc-400 transition hover:bg-white/5 hover:text-white"
            >
              ↪ Sign out
            </button>
          ) : (
            <button
              onClick={() => openAuth("login")}
              className="w-full rounded-xl bg-violet-600 px-3 py-2.5 text-left text-sm font-medium text-white transition hover:bg-violet-500"
            >
              ↪ Sign in
            </button>
          )}
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-[68px] shrink-0 items-center justify-between border-b border-white/[0.07] px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg p-2 text-zinc-400 hover:bg-white/5 md:hidden"
              aria-label="Open navigation"
            >
              ☰
            </button>

            <div>
              <h1 className="text-sm font-semibold text-zinc-100">
                JOJO Assistant
              </h1>

              <p className="text-xs text-zinc-500">
                Intelligent assistance for your work and ideas
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {session ? (
              <button
                onClick={() => {
                  if (voiceEnabled) stopSpeaking();
                  setVoiceEnabled((previous) => !previous);
                }}
                className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
                  voiceEnabled
                    ? "border-violet-500/30 bg-violet-500/10 text-violet-200"
                    : "border-white/10 text-zinc-400 hover:bg-white/5"
                }`}
              >
                {voiceEnabled ? "Voice on" : "Voice off"}
              </button>
            ) : (
              <>
                <span className="hidden text-xs text-zinc-500 sm:inline">
                  Guest mode
                </span>

                <button
                  onClick={() => openAuth("login")}
                  className="rounded-lg border border-white/10 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-white/5"
                >
                  Sign in
                </button>
              </>
            )}
          </div>
        </header>

        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto flex min-h-full w-full max-w-4xl flex-col px-4 pb-8 pt-8 sm:px-7">
           {!hasConversation && (
  <div className="flex flex-1 flex-col items-center justify-center pb-16 text-center">
    <div className="relative mb-7 h-24 w-24 shrink-0 overflow-hidden">
  <Image
    src="/jojo-logo.png"
    alt="JOJO AI robot"
    fill
    priority
    sizes="96px"
    className="object-contain"
  />
</div>

                <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                  How can I help you today?
                </h2>

                <p className="mt-4 max-w-lg text-sm leading-7 text-zinc-400">
                  Ask a question, explore an idea, write something, or
                  work through a challenge. Let's get started.
                </p>

                <div className="mt-9 grid w-full max-w-2xl grid-cols-1 gap-3 sm:grid-cols-2">
                  {[
                    {
                      title: "Learn something new",
                      description: "Understand a topic step by step.",
                      prompt:
                        "Help me understand a new topic step by step.",
                    },
                    {
                      title: "Write and create",
                      description:
                        "Develop ideas and improve your writing.",
                      prompt:
                        "Help me develop and improve a piece of writing.",
                    },
                    {
                      title: "Solve a problem",
                      description: "Think through a challenge with me.",
                      prompt: "Help me analyze and solve a problem.",
                    },
                    {
                      title: "Build something",
                      description:
                        "Plan a project or explore an idea.",
                      prompt:
                        "Help me plan and build a software project.",
                    },
                  ].map((item) => (
                    <button
                      key={item.title}
                      onClick={() => setInput(item.prompt)}
                      className="rounded-2xl border border-white/[0.09] bg-[#19191f] p-4 text-left transition hover:border-violet-500/40 hover:bg-[#202027]"
                    >
                      <p className="text-sm font-medium text-zinc-200">
                        {item.title}
                      </p>

                      <p className="mt-1.5 text-xs leading-5 text-zinc-500">
                        {item.description}
                      </p>
                    </button>
                  ))}
                </div>

                {!session && (
                  <p className="mt-7 text-xs text-zinc-500">
                    You're using JOJO as a guest.{" "}
                    <button
                      onClick={() => openAuth("signup")}
                      className="font-medium text-violet-300 hover:text-violet-200"
                    >
                      Create an account
                    </button>{" "}
                    to save your conversations.
                  </p>
                )}
              </div>
            )}

            <div className="space-y-8">
              {messages.map((message) => (
                <article key={message.id} className="group">
                  {message.role === "user" ? (
                    <div className="flex justify-end">
                      <div className="max-w-[88%] rounded-3xl rounded-br-lg bg-[#292932] px-5 py-3.5 text-sm leading-7 text-zinc-100 sm:max-w-[78%]">
                        <div className="whitespace-pre-wrap break-words">
                          {message.content}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="flex gap-3 sm:gap-4">
                     <div className="relative h-9 w-9 shrink-0 overflow-hidden rounded-xl">
  <Image
    src="/jojo-logo.png"
    alt="JOJO AI"
    fill
    sizes="36px"
    className="object-contain"
  />
</div>

                      <div className="min-w-0 flex-1 pt-1">
                        <p className="mb-2 text-xs font-semibold text-zinc-300">
                          JOJO
                        </p>

                        {message.content ? (
                          <div className="whitespace-pre-wrap break-words text-sm leading-8 text-zinc-200">
                            {message.content}
                          </div>
                        ) : loading ? (
                          <div className="flex items-center gap-2 py-2 text-sm text-zinc-500">
                            <span className="flex gap-1">
                              <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-violet-400" />
                              <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-violet-400 [animation-delay:120ms]" />
                              <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-violet-400 [animation-delay:240ms]" />
                            </span>
                            Generating response...
                          </div>
                        ) : null}

                        {message.id !== "welcome" && message.content && (
                          <div className="mt-3 flex items-center gap-1 opacity-100 transition sm:opacity-0 sm:group-hover:opacity-100">
                            <button
                              onClick={() => void copyMessage(message)}
                              className="rounded-lg px-2.5 py-1.5 text-xs text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200"
                            >
                              {copiedId === message.id
                                ? "Copied"
                                : "Copy"}
                            </button>

                            {session && (
                              <button
                                onClick={() =>
                                  speakingId === message.id
                                    ? stopSpeaking()
                                    : void playElevenLabsSpeech(
                                        message.content,
                                        message.id
                                      )
                                }
                                className="rounded-lg px-2.5 py-1.5 text-xs text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200"
                              >
                                {speakingId === message.id
                                  ? "Stop audio"
                                  : "Listen"}
                              </button>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </article>
              ))}

              {liveTranscript && (
                <div className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl border border-violet-500/30 bg-violet-500/10 px-4 py-3 text-sm text-violet-200">
                    <p className="mb-1 text-xs text-violet-400">
                      Voice input
                    </p>
                    {liveTranscript}
                  </div>
                </div>
              )}
            </div>

            <div ref={bottomRef} />
          </div>
        </main>

        <footer className="shrink-0 px-3 pb-4 pt-3 sm:px-6 sm:pb-6">
          <div className="mx-auto max-w-4xl">
            {(voiceError || authError) && (
              <div className="mb-3 rounded-xl border border-red-500/20 bg-red-500/10 px-4 py-3 text-xs text-red-300">
                {voiceError || authError}
              </div>
            )}

            <div className="rounded-[26px] border border-white/10 bg-[#1b1b22] p-2 shadow-2xl shadow-black/20 transition focus-within:border-violet-500/40">
              <textarea
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (
                    event.key === "Enter" &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault();
                    void sendMessage();
                  }
                }}
                placeholder="Message JOJO..."
                rows={2}
                className="max-h-40 min-h-[52px] w-full resize-none bg-transparent px-4 py-3 text-sm leading-6 text-white outline-none placeholder:text-zinc-500"
                disabled={loading}
              />

              <div className="flex items-center justify-between px-2 pb-1">
                <div className="flex items-center gap-2">
                  {session && (
                    <button
                      type="button"
                      onClick={toggleLiveSession}
                      disabled={loading && !liveMode}
                      className={`rounded-xl px-3 py-2 text-xs font-medium transition ${
                        liveMode
                          ? "bg-red-500/15 text-red-300 hover:bg-red-500/25"
                          : "text-zinc-400 hover:bg-white/5 hover:text-zinc-200"
                      }`}
                    >
                      {isListening
                        ? "● Listening"
                        : liveMode
                          ? "End voice"
                          : "Voice"}
                    </button>
                  )}

                  {speakingId && (
                    <button
                      type="button"
                      onClick={() => {
                        stopSpeaking();

                        if (liveModeRef.current) {
                          void startLiveMicrophone();
                        }
                      }}
                      className="rounded-lg px-2 py-2 text-xs text-red-300 hover:bg-red-500/10"
                    >
                      Interrupt
                    </button>
                  )}
                </div>

                <button
                  onClick={() => void sendMessage()}
                  disabled={loading || !input.trim()}
                  className="flex h-10 w-10 items-center justify-center rounded-xl bg-violet-600 text-lg font-semibold text-white transition hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-30"
                  aria-label="Send message"
                >
                  ↑
                </button>
              </div>
            </div>

            <p className="mt-3 text-center text-[11px] text-zinc-600">
              JOJO can make mistakes. Verify important information.
              {!session && " Guest conversations are not saved."}
            </p>

            {liveMode && session && (
              <div className="mt-2 flex items-center justify-center gap-2 text-xs text-violet-300">
                <span
                  className={`h-2 w-2 rounded-full ${
                    isListening
                      ? "animate-pulse bg-red-400"
                      : "bg-violet-400"
                  }`}
                />

                {isListening
                  ? "Listening for your voice"
                  : "Voice conversation is active"}

                <button
                  onClick={stopLiveSessionAndVoice}
                  className="ml-2 text-zinc-500 hover:text-white"
                >
                  End
                </button>
              </div>
            )}
          </div>
        </footer>
      </div>
    </div>
  );
}