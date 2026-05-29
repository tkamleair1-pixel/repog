import { useState } from 'react';
import { Navbar } from './components/Navbar';
import { HeroSection } from './components/HeroSection';
import { BackgroundVideo } from './components/BackgroundVideo';
import { FiltersSidebar, type FiltersState } from './components/FiltersSidebar';
import { ResultsGrid } from './components/ResultsGrid';
import { ExplanationPanel } from './components/ExplanationPanel';
import { AboutPage } from './components/AboutPage';
import { ContactModal } from './components/ContactModal';
import { mockRepositories, type Repository } from './mockData';

function App() {
  const [view, setView] = useState<'home' | 'about'>('home');
  const [contactOpen, setContactOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [hasSearched, setHasSearched] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [selectedRepo, setSelectedRepo] = useState<Repository | null>(null);
  
  const [filters, setFilters] = useState<FiltersState>({
    difficulty: [],
    language: [],
    health: [],
    useCase: []
  });

  const handleSearch = () => {
    setView('home'); // Ensure we are on home view when searching
    setIsSearching(true);
    setHasSearched(true);
    
    // Simulate premium semantic indexing latency (shimmer loading skeletons)
    setTimeout(() => {
      setIsSearching(false);
    }, 1000);
  };

  const handleNavigate = (newView: 'home' | 'about') => {
    setView(newView);
  };

  // Real-time dynamic search and filter resolver
  const filteredRepositories = mockRepositories.filter((repo) => {
    // 1. Search Query Resolver (matches name, owner, description, tech badges, and use cases)
    if (searchQuery.trim() && searchQuery !== 'Listening...') {
      const query = searchQuery.toLowerCase();
      const matchesQuery = 
        repo.name.toLowerCase().includes(query) ||
        repo.owner.toLowerCase().includes(query) ||
        repo.description.toLowerCase().includes(query) ||
        repo.techStack.some((tech) => tech.toLowerCase().includes(query)) ||
        repo.useCase.toLowerCase().includes(query) ||
        repo.language.toLowerCase().includes(query);
      
      if (!matchesQuery) return false;
    }

    // 2. Difficulty Sidebar Filter
    if (filters.difficulty.length > 0 && !filters.difficulty.includes(repo.difficulty)) {
      return false;
    }

    // 3. Language Sidebar Filter
    if (filters.language.length > 0 && !filters.language.includes(repo.language)) {
      return false;
    }

    // 4. Use Case Sidebar Filter
    if (filters.useCase.length > 0 && !filters.useCase.includes(repo.useCase)) {
      return false;
    }

    // 5. Repo Health Sidebar Filter
    if (filters.health.length > 0) {
      const matchesHealth = filters.health.some((healthVal) => {
        if (healthVal === 'Active') return repo.activity === 'Active';
        if (healthVal === 'Recently Updated') return repo.activity === 'Recently Updated';
        if (healthVal === 'Most Starred') return repo.stars >= 2000;
        return false;
      });
      if (!matchesHealth) return false;
    }

    return true;
  });

  return (
    <div className="relative min-h-screen w-full overflow-hidden bg-white flex flex-col justify-between">
      
      {/* Background Video & Gradient Overlay Layer (z-0) */}
      <BackgroundVideo />

      {/* Navigation Bar (z-10) */}
      <Navbar 
        currentView={view} 
        onNavigate={handleNavigate} 
        onReachUs={() => setContactOpen(true)} 
      />

      {/* Main View Renderer */}
      {view === 'home' ? (
        <>
          {/* Minimizable Hero Section (z-10) */}
          <HeroSection 
            searchQuery={searchQuery}
            setSearchQuery={setSearchQuery}
            onSearch={handleSearch}
            hasSearched={hasSearched}
          />

          {/* Interactive Search Results & Sidebar Section (z-10) */}
          {hasSearched && (
            <main className="relative z-10 w-full max-w-7xl mx-auto px-8 pb-32 animate-fade-rise">
              <div className="flex flex-col md:flex-row gap-8 items-start">
                
                {/* Left Hand Filters Sidebar */}
                <FiltersSidebar 
                  filters={filters}
                  onChange={setFilters}
                />

                {/* Right Hand Repo Cards Grid */}
                <ResultsGrid 
                  repositories={filteredRepositories}
                  isLoading={isSearching}
                  onSelectRepo={setSelectedRepo}
                />

              </div>
            </main>
          )}
        </>
      ) : (
        /* Rich Text About Platform Panel (z-10) */
        <AboutPage />
      )}

      {/* Slide-out AI Explanation & Radar Graph Side Panel (z-50) */}
      <ExplanationPanel 
        repo={selectedRepo}
        onClose={() => setSelectedRepo(null)}
      />

      {/* Center Floating Reach-Us Contact Card Modal (z-50) */}
      <ContactModal 
        isOpen={contactOpen} 
        onClose={() => setContactOpen(false)} 
      />

      {/* Premium Minimalist Footer (z-10) */}
      <footer className="relative z-10 w-full px-8 py-6 text-center text-xs text-[#6F6F6F] font-sans border-t border-black/5 bg-white/40 backdrop-blur-sm select-none mt-auto">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row justify-between items-center gap-4">
          <p>© 2026 RepoGenius. Designing the future of semantic source discovery.</p>
          <div className="flex gap-6">
            <a href="#privacy" className="hover:text-black transition-colors">Privacy Policy</a>
            <a href="#terms" className="hover:text-black transition-colors">Terms of Service</a>
          </div>
        </div>
      </footer>
      
    </div>
  );
}

export default App;
