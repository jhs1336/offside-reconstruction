import { useEffect, useState } from 'react';
import { pictureFailed } from '../api-url';

/**
 * Returns `url` once the browser has finished loading that image, and null
 * until then. Showing a frame only after it has loaded means clicks always
 * land on real pixels.
 */
export function useLoadedImage(url: string): string | null {
  const [loaded, setLoaded] = useState<string | null>(null);
  useEffect(() => {
    const image = new Image();
    image.onload = () => setLoaded(url);
    image.onerror = () => pictureFailed(url);
    image.src = url;
    return () => {
      image.onload = null;
      image.onerror = null;
    };
  }, [url]);
  return loaded === url ? url : null;
}
