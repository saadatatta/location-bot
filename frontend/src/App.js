import React, { useState } from 'react';
import { RMap, RMarker, RNavigationControl } from 'maplibre-react-components';
import "maplibre-gl/dist/maplibre-gl.css";
import "maplibre-theme/icons.default.css";
import "maplibre-theme/modern.css";

const MAP_STYLE_URL = `https://tiles.locationiq.com/v3/streets/vector.json?key=${process.env.REACT_APP_LOCATIONIQ_API_KEY}`;


function App() {
  const [messages, setMessages] = useState([
    { text: "Hello! I'm your Location QA Bot. Ask me anything about locations!", isUser: false }
  ]);
  const [inputText, setInputText] = useState('');
  const [locations, setLocations] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (inputText.trim()) {
      // Add user message
      const userMessage = { text: inputText, isUser: true };
      setMessages(prev => [...prev, userMessage]);
      setIsLoading(true);

      try {
        const response = await fetch('http://localhost:8000/api/v1/search?query=' + inputText);
        const data = await response.json();
        
        if (response.ok) { // This checks for 200-299 status codes
          setLocations(data.result);
        } else {
          // Handle different error status codes
          const errorMessage = data.error || `Request failed with status ${response.status}`;
          setMessages(prev => [...prev, { text: errorMessage, isUser: false }]);
        }
      } catch (error) {
        setMessages(prev => [...prev, { text: `Network error: ${error.message}`, isUser: false }]);
      } finally {
        setIsLoading(false);
      }

      setInputText('');
    }
  };

  return (
    <div className="container">
      <div className="row">
        <div className="col-12">
          <h1 className="text-center mb-4">Location QA Bot</h1>
          
          <div className="chat-container mb-3">
            {messages.map((message, index) => (
              <div 
                key={index} 
                className={`message ${message.isUser ? 'user-message' : 'bot-message'}`}
              >
                {message.text}
              </div>
            ))}
          </div>
          
          <form onSubmit={handleSubmit}>
            <div className="input-group">
              <input
                type="text"
                className="form-control"
                placeholder="Ask a question about locations..."
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
              />
              <button className="btn btn-primary" type="submit" disabled={isLoading}>
                {isLoading ? 'Sending...' : 'Send'}
              </button>
            </div>
          </form>

          <div>
            <h2>Locations</h2>
            <ul>
              {locations.map((location) => (
                <div style={{ height: '300px' }} key={location.place_id}>
                  <RMap
                    minZoom={6}
                    initialCenter={[location.lon, location.lat]}
                    initialZoom={11}
                    mapStyle={"https://openmaptiles.geo.data.gouv.fr/styles/osm-bright/style.json"}
                  >
                    <RMarker longitude={location.lon} latitude={location.lat} />
                  </RMap>
                </div>
                
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App; 
