import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

/** 24×24 filled sort chevron for table column headers. */
export function ChevronSortDown(props: IconProps) {
  return (
    <svg viewBox="0 0 24 24" fill="none" aria-hidden {...props}>
      <path
        d="M12.7071 15.2929C12.3166 15.6834 11.6834 15.6834 11.2929 15.2929L7.70711 11.7071C7.07714 11.0771 7.52331 10 8.41421 10H15.5858C16.4767 10 16.9229 11.0771 16.2929 11.7071L12.7071 15.2929Z"
        fill="currentColor"
      />
    </svg>
  );
}
