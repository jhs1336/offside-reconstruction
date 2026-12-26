/** Something that breaks while it is drawn takes only itself off the screen, not the whole app. */
import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  readonly children: ReactNode;
  /** In its place; `again` draws it once more. */
  readonly instead: (error: Error, again: () => void) => ReactNode;
  readonly onError?: () => void;
}

export class Boundary extends Component<Props, { readonly error: Error | null }> {
  override state: { readonly error: Error | null } = { error: null };
  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }
  override componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(error, info.componentStack);
    this.props.onError?.();
  }
  override render() {
    return this.state.error === null ? this.props.children : this.props.instead(this.state.error, () => this.setState({ error: null }));
  }
}
