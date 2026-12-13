import type { ReactNode } from 'react'
import { Layout } from './components/Layout'
import { AuthProvider } from './context/AuthContext'
import { RouterProvider, useRouter } from './context/RouterContext'
import { AdminPage } from './pages/AdminPage'
import { CollectionPage } from './pages/CollectionPage'
import { CommunicatePage } from './pages/CommunicatePage'
import { DictionaryPage } from './pages/DictionaryPage'
import { GuidePage } from './pages/GuidePage'
import { HistoryPage } from './pages/HistoryPage'
import { HomePage } from './pages/HomePage'
import { LoginPage } from './pages/LoginPage'
import { QuickPhrasesPage } from './pages/QuickPhrasesPage'

const pages: Record<string, ReactNode> = {
  '/': <HomePage />,
  '/communicate': <CommunicatePage />,
  '/dictionary': <DictionaryPage />,
  '/quick-phrases': <QuickPhrasesPage />,
  '/history': <HistoryPage />,
  '/guide': <GuidePage />,
  '/login': <LoginPage />,
  '/admin': <AdminPage />,
  '/collection': <CollectionPage />,
}

function CurrentPage() {
  const { path } = useRouter()
  return <Layout>{pages[path] ?? <HomePage />}</Layout>
}

export default function App() {
  return <RouterProvider><AuthProvider><CurrentPage /></AuthProvider></RouterProvider>
}

