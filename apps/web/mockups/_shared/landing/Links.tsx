/** The two things every page is for. Neither leads anywhere yet: `data-later` makes the mockups' bar say so. */
import type { AnchorHTMLAttributes, ReactNode } from 'react';

type Props = Omit<AnchorHTMLAttributes<HTMLAnchorElement>, 'href'> & { readonly children: ReactNode };
const stay = (e: { preventDefault: () => void }) => e.preventDefault();

export const WebLink = (props: Props) => <a {...props} href="#website" data-later="" onClick={stay} />;
export const DownloadLink = (props: Props) => <a {...props} href="#download" data-later="" onClick={stay} />;
export const SourceLink = (props: Props) => <a {...props} href="#source" data-later="" onClick={stay} />;
