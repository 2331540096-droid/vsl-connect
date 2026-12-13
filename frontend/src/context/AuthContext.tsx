import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { api, login as loginRequest } from '../services/api'
import type { User } from '../types'

type AuthValue = {
  user: User | null
  loading: boolean
  login: (email: string, password: string) => Promise<void>
  register: (email: string, displayName: string, password: string) => Promise<void>
  logout: () => void
}

const AuthContext = createContext<AuthValue | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (!localStorage.getItem('access_token')) {
      setLoading(false)
      return
    }
    api<User>('/auth/me')
      .then(setUser)
      .catch(() => localStorage.removeItem('access_token'))
      .finally(() => setLoading(false))
  }, [])

  const value = useMemo<AuthValue>(() => ({
    user,
    loading,
    login: async (email, password) => {
      const result = await loginRequest(email, password)
      localStorage.setItem('access_token', result.access_token)
      setUser(result.user)
    },
    register: async (email, displayName, password) => {
      const result = await api<{ access_token: string; user: User }>('/auth/register', {
        method: 'POST',
        body: JSON.stringify({ email, display_name: displayName, password }),
      })
      localStorage.setItem('access_token', result.access_token)
      setUser(result.user)
    },
    logout: () => {
      localStorage.removeItem('access_token')
      setUser(null)
    },
  }), [loading, user])

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const value = useContext(AuthContext)
  if (!value) throw new Error('useAuth phải nằm trong AuthProvider')
  return value
}

