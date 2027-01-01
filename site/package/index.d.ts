/** Part of a finished sentence. doubt: a medicine name, number or unit to confirm. Not every mistake is marked. */
export interface Part { text: string; doubt: boolean }

export interface Options {
  /** Another address for the model file, for example on your own server. */
  modelUrl?: string;
  /** Stops the download. */
  signal?: AbortSignal;
  /** Download progress. size is 0 when the server does not say. */
  onProgress?(p: { bytes: number; size: number }): void;
  /** A finished sentence. */
  onSentence?(parts: Part[]): void;
  /** The sentence still being said; it changes. "" when it is finished. Medicine names are held back as "…". */
  onPreview?(text: string): void;
  /** Loudness of the microphone, 0 to 1, for the last `seconds`. */
  onLevel?(peak: number, seconds: number): void;
  onStats?(s: { heard: number; busy: number; late: number; memory: number }): void;
  /** The microphone was disconnected. */
  onLost?(): void;
  onError?(e: Error): void;
}

export class Dictation {
  /** Whether this browser has what is needed. */
  static supported(): boolean;
  /** Fetches the model (46 MB, kept in the browser) and starts the engine. */
  static open(options?: Options): Promise<Dictation>;
  /** Asks for the microphone. Throws what getUserMedia throws, such as NotAllowedError. */
  start(deviceId?: string): Promise<void>;
  /** Stops the microphone and waits for the last sentence. */
  stop(): Promise<void>;
  /** Transcribes a sound or video file. */
  file(blob: Blob): Promise<void>;
  /** Frees the memory. */
  close(): void;
}

export const MODEL_URL: string;
