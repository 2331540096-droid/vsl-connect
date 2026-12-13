import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type AnchorHTMLAttributes,
  type MouseEvent,
  type ReactNode,
} from 'react'

type NavigateOptions = { replace?: boolean }
type RouterValue = { path: string; navigate: (to: string, options?: NavigateOptions) => void }

const RouterContext = createContext<RouterValue | null>(null)
const NAVIGATION_EVENT = 'vsl:navigate'

export function RouterProvider({ children }: { children: ReactNode }) {
  const [path, setPath] = useState(window.location.pathname)

  useEffect(() => {
    const update = () => setPath(window.location.pathname)
    window.addEventListener('popstate', update)
    window.addEventListener(NAVIGATION_EVENT, update)
    return () => {
      window.removeEventListener('popstate', update)
      window.removeEventListener(NAVIGATION_EVENT, update)
    }
  }, [])

  const value = useMemo<RouterValue>(() => ({
    path,
    navigate: (to, options) => {
      if (options?.replace) window.history.replaceState({}, '', to)
      else window.history.pushState({}, '', to)
      window.dispatchEvent(new Event(NAVIGATION_EVENT))
      window.scrollTo({ top: 0, behavior: 'smooth' })
    },
  }), [path])

  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>
}

export function useRouter() {
  const value = useContext(RouterContext)
  if (!value) throw new Error('Router component is missing')
  return value
}

type LinkProps = AnchorHTMLAttributes<HTMLAnchorElement> & { to: string }

export function Link({ to, onClick, children, ...props }: LinkProps) {
  const { navigate } = useRouter()
  function follow(event: MouseEvent<HTMLAnchorElement>) {
    onClick?.(event)
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey) return
    event.preventDefault()
    navigate(to)
  }
  return <a href={to} onClick={follow} {...props}>{children}</a>
}

export function NavLink({ to, className = '', ...props }: LinkProps) {
  const { path } = useRouter()
  const active = path === to
  return <Link to={to} className={`${className} ${active ? 'active' : ''}`.trim()} aria-current={active ? 'page' : undefined} {...props} />
}

export function Redirect({ to }: { to: string }) {
  const { navigate } = useRouter()
  useEffect(() => navigate(to, { replace: true }), [navigate, to])
  return null
}

